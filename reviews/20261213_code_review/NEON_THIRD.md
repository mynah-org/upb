### Summary Table

| Item | Status | Severity | Evidence (location, concrete input / proof) |
|---|---|---|---|
| **1a. Step count limited to 9 digits** (`standalone/guards.sh:17,22,24`) | **CLOSED** | — | `^[1-9][0-9]{0,8}$` + `10#$steps <= UPB_SMOKE_CAP` (`10`, hardcoded) rejects `0`, negatives, octal-looking (`012`), empty, non-numeric, and 64-bit overflows (`9223372036854775808`). (Minor doc drift: line 4 still names `UPB_SMOKE_MAX_STEPS`.) |
| **1b. Recursive comparison of `upbn/` with pinned list** (`standalone/guards.sh:47-57`) | **OPEN** | Low | `os.walk(os.path.join(repo, "upbn"))` uses `followlinks=False` and filters `(".py", ".so", ".pyd")` only. Concrete failing inputs: (i) sourceless bytecode `upbn/extra.pyc` outside `__pycache__`; (ii) symlinked sub-package dir `upbn/sub -> /other/pkg` containing `loss.py`. Python imports both; `extra` is empty. (Also `run_train.sh:43` hashes `"$UPB_REPO"/upbn/*.py` non-recursively.) |
| **1c. Finished-run check before any record is written** (`standalone/run_train.sh:21-24`) | **CLOSED** | — | Line 24 exits 6 before `upb_guard_gate` (25), `upb_guard_budget` (27), `upb_guard_donor` (37), and `mkdir -p "$RUN"` (41); verified by `test_standalone_guards.py:153-155`. |
| **1d. Dated gate & receipt records** (`standalone/guards.sh:12,23,71`) | **OPEN** | Low | `upb_guard_gate:23` uses `gate.<ts>.$$.txt`, but `upb_guard_budget:12` (`budget_guard.<ts>.json`) and `upb_guard_donor:71` (`donor_receipt.<ts>.txt`) omit `.$$`: two calls in the same second overwrite each other's record (and two calls to `upb_guard_gate` within 1 s in one shell process collide). `donor_receipt` output (line 91) also omits `dev_manifest_sha256` and `language`. |
| **1e. Licence receipt covers dev manifest & language** (`standalone/guards.sh:81-86`, `standalone/run_train.sh:10-15,25-38`) | **OPEN** | Medium | (i) `guards.sh:82-86`: `if r.get("language") != lang:` is nested inside `if dev:`. Input `upb_guard_donor man rec dir "" "wrong_lang"` skips the language check and exits 0. Missing `dev` file raises an unhandled `FileNotFoundError` traceback on line 83 (still exits 4 via `|| return 4`). (ii) `run_train.sh:10-11` claims no-machine-state checks run before disk/budget, but `upb_guard_donor` runs at line 37 *after* `upb_guard_gate` (25), `upb_need_free 25` (26), and `upb_guard_budget` (27), and line 14 does not check `UPB_DONOR_RECEIPT` non-empty — so a missing/bad receipt writes gate/budget records or fails on disk/peer first. |
| **1f. `fetch.sh`: names & `mktemp`** (`experiments/nc1/fetch.sh:11,17,33`) | **CLOSED** | — | Name regex `^[A-Za-z0-9][A-Za-z0-9._-]*$` blocks `.`, `..`, leading `-`, `/`, metacharacters; `mktemp -d` creates temp dir on same filesystem as `$dst`. (Minor: line 33 `.fetch_failed_$name.<ts>` omits `.$$`, so two failures in one second nest the second `$tmp` inside the first.) |
| **1g. `fetch.sh`: byte comparison** (`experiments/nc1/fetch.sh:23-24`) | **NEW DEFECT** | **High** | `awk '{s+=$1} END {print s+0}'` uses default `OFMT="%.6g"`. On `mawk` (Ubuntu/DGX default `/usr/bin/awk`) above `2^31` bytes (≈2.15 GB, e.g. audio/checkpoint dir) or BSD/POSIX `awk` above `10^6` bytes (1 MB), `print s+0` outputs 6-digit scientific notation (e.g. `2.14748e+09`), so a truncated transfer missing KB/MB matches `n_remote == n_local`. Also `find` exit status is ignored: if `-printf` or `find` fails on both sides, both yield `<n>/0` and compare equal. |
| **1h. `fetch.sh`: transfer `set -e` / `pipefail` abort** (`experiments/nc1/fetch.sh:19,23`) | **NEW DEFECT** | **High** | Line 14 shows callers run under `set -e` (and typically `pipefail`), yet line 19 `ssh ... \| tar xf - -C "$tmp"` and line 23 `n_remote=$(ssh ... \| awk ...)` are unguarded. Any `tar xf` error (or `ssh` drop under `pipefail`) aborts the calling script immediately before `PIPESTATUS` (line 20) or temp quarantine/return 2 (line 33). |
| **1i. `fetch.sh`: SSH timeouts** (`experiments/nc1/fetch.sh:14,19,23`) | **OPEN** | Medium | `ConnectTimeout=15` bounds only the initial handshake; a peer/network stall mid-transfer hangs `ssh` indefinitely without `-o ServerAliveInterval=15 -o ServerAliveCountMax=3`. |
| **1j. `verdicts.py`: table counts & boundaries** (`experiments/nc1/verdicts.py:41-54,70-93,118-131`) | **OPEN** | Medium | Table counts (`counts()`, lines 41-46) and disjointness of `ACQUIRED`/`PARTIAL`/`ABSENT` boundaries are closed (minor: `counts()` omits `above("twin_decoded_twin", "twin_read", ...)` and accepts non-integer floats like `1.5`). **Still open:** plan thresholds in `evaluator_status()` (lines 70-73) do not check `math.isfinite` or `bool` (or `[-1, 1]` for `margin`). Concrete failing inputs: `{"kind": "joint", "spread": 10, "acquired_min": float("inf")}` marks *any* absent level `SUPPORTED`; `{"kind": "margin", "absent_max": 1.5, "acquired_min": 2.0}` marks a 100% false-alarm control `SUPPORTED`; booleans (`spread=True, acquired_min=True`) pass. |
| **1k. `stit.select`: exact ties by rounding** (`src/stit/select.py:220-223`) | **NEW DEFECT** | Medium | `round(-gain(i), 9)` uses absolute 1e-9 rounding. (i) Positive gains `< 5e-10` collapse to `0.0` and lose to zero-gain rows with smaller `id` (input: `id="a", quality=0.0` vs `id="b", quality=1e-9`, `duration=10.0`, `budget=10.0` picks `"a"`). Realistic long/low-quality/residual/rare-weight rows hit `1e-8..1e-10`, inverting gains differing by several percent. (ii) Equal gains with `2e-16` noise straddling `k*1e-9 + 5e-10` still round to different values and flip tie order. |
| **1l. `stit.select`: progress guard** (`src/stit/select.py:228-246`) | **CLOSED** | — | Proof below (Q5): for any valid selection `stale <= len(heap) <= 2*len(heap)+10` (cannot false-refuse), and total iterations `<= N*(N+12)` (cannot non-terminate). |
| **1m. `stit.select`: retention profile copy & bad values** (`src/stit/select.py:86,109-111,168-195`) | **CLOSED** | — | `{**PROFILES["retention"]}` carries `"other_weight": 0.05` and fails closed without `protect`; bare-string `protect`/`exclude` and bad `quality`/`residual`/`context_weight`/`other_weight`/`speaker_bonus` are rejected. (Pre-existing adjacent gaps outside the diff: custom `weights` dict values, `target`/`context_target` finiteness, and `budget_s`/`speaker_cap_s = nan` are unvalidated.) |
| **1n. `stit.identity`: `deleted()`/`account` agreement** (`src/stit/identity.py:47,63-66,78`) | **CLOSED** | — | Both `account` and `evidence` call `deleted(token)` (`op == "del" or token.get("decoded") is None`). |
| **1o. `stit.identity`: finite threshold** (`src/stit/identity.py:124-136`) | **CLOSED** (code) / **OPEN** (test) | Medium (test) | Code loops over `finite` only and checks `math.isfinite(best[1])`, so a cell never holds `Infinity`. However, `test_case_cells_are_json_and_old_pair_cells_are_not_identity` (`tests/test_identity.py:240-254`) deletes *all* fit-half positives so `_threshold` exits on line 127 before the loop — reverting `for t in finite + [math.inf]:` passes all tests. |
| **1p. `stit.identity`: mode check** (`src/stit/identity.py:271,314`) | **CLOSED** | — | Both `judge()` and `joint()` reject `mode != ONE_VS_REST`; both tested in `tests/test_identity.py:255-257`. |
| **1q. `stit.identity`: truth values (`marked`) & evidence validation** (`src/stit/identity.py:81-89,292-296,331-333`) | **CLOSED** | — | `marked` validated across `tg + tw` and tested consistently with `bool()`; `floor` and posteriors validated for finite/sign/parseability. (Minor: `0.0`/`1.0` pass `in (True, False, 0, 1)`.) |

---

### Detailed Answers

#### 1 & 2. Second-round fixes and newly introduced defects

The items that are **not** completely closed or that **introduced new defects** are:

1. **`experiments/nc1/fetch.sh:19,23` (NEW DEFECT, High — `set -e`/`pipefail` aborts before `PIPESTATUS` and cleanup)**
   - **Input / trigger:** Any interrupted `ssh` stream (under `set -eo pipefail`) or `tar xf` error (under `set -e`) during `upb_fetch`.
   - **Effect:** The calling script aborts immediately on line 19 (or line 23) without checking `PIPESTATUS`, without moving `$tmp` to `.fetch_failed_*`, and without returning `2`.
   - **Minimal fix:**
     ```bash
     local ps=(0 0)
     ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
       "$UPB_PEER_SSH" "cd ~/upb-runtime/exp/nc1/$arm && tar cf - -- $name" | tar xf - -C "$tmp" || ps=("${PIPESTATUS[@]}")
     if [[ "${ps[0]}" == 0 && "${ps[1]}" == 0 && -s "$tmp/$name/results.json" ]]; then ok=1; fi
     ```
     And on line 23 append `|| n_remote=""`.

2. **`experiments/nc1/fetch.sh:23-24` (NEW DEFECT, High — `awk` `OFMT` scientific notation and silent `find` failure)**
   - **Input / trigger:** A directory totaling `>= 2^31` bytes (≈2.15 GB on Ubuntu `mawk`) or `>= 10^6` bytes (1 MB on BSD/POSIX `awk`), with a file truncated by e.g. 4 KB; or `find -printf` failing on both hosts.
   - **Effect:** `awk '{s+=$1} END {print s+0}'` formats `s` via `%.6g` (6 significant digits), so remote and truncated local totals render identically and the corrupt transfer is moved into `$dst`.
   - **Minimal fix:** Replace `print s+0` with `printf "%.0f\n", s` (or compute `count/bytes` via `python3` `os.walk` + `os.lstat` with non-zero exit on error) and check the remote/local command exit status.

3. **`src/stit/select.py:220-223` (NEW DEFECT, Medium — absolute 9-decimal rounding distorts small gains and still splits boundary ties)**
   - **Input / trigger:**
     - `rows = [{"id": "a", "ipa": "p", "duration": 10.0, "speaker": "s", "quality": 0.0}, {"id": "b", "ipa": "p", "duration": 10.0, "speaker": "s", "quality": 1e-9}]`, `budget_s=10.0`, `context=False`, `weights="uniform"` -> picks `"a"` (gain `0.0`) over `"b"` (gain `6.93e-11`).
     - Any two mathematically equal rows whose gain lands at `k*1e-9 + 5e-10 ± 1e-16` round to different values (`-k*1e-9` vs `-(k+1)*1e-9`).
   - **Minimal fix:** If rounding is kept, round to **relative** precision (e.g., `float(f"{-g:.12g}")`, preserving 12 significant digits at every scale while keeping `0.0` distinct from positive values); or compare raw `-gain(i)` directly and rely on `gain(i)` being identical for identical inputs (plus the already-sound `stale` guard).

4. **`standalone/guards.sh:82-86` & `standalone/run_train.sh:10-15,25-38` (OPEN, Medium — `upb_guard_donor` language guard nesting & launcher guard order)**
   - **Input / trigger:**
     - `upb_guard_donor man rec dir "" "xx"` exits `0` even though `r["language"] == "fr"`.
     - `run_train.sh` with `UPB_DONOR_MANIFEST`, `UPB_DONOR_DEV_MANIFEST`, `UPB_DONOR_LANGUAGE` set and missing/invalid `UPB_DONOR_RECEIPT` runs `upb_guard_gate`, `upb_need_free 25`, and `upb_guard_budget` (writing `guards/gate.*` and `guards/budget_guard.*`) before reaching `upb_guard_donor`.
   - **Minimal fix:** In `guards.sh:82-86`, split `if dev:` and `if lang:` into independent checks and move `open(dev, "rb")` inside `try...except`; in `run_train.sh`, require `UPB_DONOR_RECEIPT` on line 14 and move `upb_guard_donor` above `upb_need_free 25` and `upb_guard_budget` (and before `upb_guard_gate`, or alongside it before disk/budget).

5. **`experiments/nc1/verdicts.py:70-73` (OPEN, Medium — non-finite/bool/out-of-range plan thresholds)**
   - **Input / trigger:** `cap = {"kind": "joint", "spread": 10, "acquired_min": float("inf"), ...}` or `{"kind": "margin", "absent_max": 1.5, "acquired_min": 2.0, ...}` or boolean thresholds.
   - **Minimal fix:** Validate `spread`, `acquired_min`, `absent_max` with `not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x)` (and `-1.0 <= absent_max < acquired_min <= 1.0` for `margin`), and add `above("twin_decoded_twin", "twin_read", ...)` in `counts()`.

6. **`standalone/guards.sh:12,71` & `experiments/nc1/fetch.sh:33` (OPEN, Low — same-second filename collisions)**
   - **Minimal fix:** Append `.$$` (or use `mktemp`) for `budget_guard.<ts>.$$.json`, `donor_receipt.<ts>.$$.txt`, and `.fetch_failed_$name.<ts>.$$`; include `dev_manifest_sha256` and `language` in `donor_receipt` text.

7. **`standalone/guards.sh:53-55` (OPEN, Low — `.pyc` and symlinked subdirs under `upbn/`)**
   - **Minimal fix:** Include `".pyc"` in the suffix tuple (since `__pycache__` is already pruned, any remaining `.pyc` is a sourceless importable module) and pass `followlinks=True` (with visited-inode cycle guard) or reject symlinked directories under `upbn/`.

---

#### 3. Shell-specific numeric handling inventory

Every numeric comparison/computation in `standalone/guards.sh`, `standalone/run_train.sh`, and `experiments/nc1/fetch.sh`:

| Location | Expression | Value source | Can malformed / huge / negative / octal / empty / non-numeric change decision? |
|---|---|---|---|
| `guards.sh:24` | `(( 10#$steps <= UPB_SMOKE_CAP ))` | Caller (`$2` / `--steps`) vs constant `10` | **No**, guarded by line 22 `^[1-9][0-9]{0,8}$` + `10#` (only caveat: non-C locale `[0-9]` theoretical edge; `UPB_SMOKE_CAP` not `readonly`). |
| `run_train.sh:18` | `for ((i = 0; i < ${#args[@]}; i++))` | Bash array length | **No** (internal non-negative int). |
| `run_train.sh:24` | `(( ! RESUME ))` | Internal `0`/`1` flag | **No** (never assigned caller text). |
| `run_train.sh:31` | `(( HAS_SAVE ))` | Internal `0`/`1` flag | **No** (never assigned caller text). |
| `run_train.sh:26` | `upb_need_free 25` | Literal `25` + `UPB_MIN_FREE_GB` from `local.env` (body in `env.sh`, outside pasted scope) | **Not verifiable from pasted files** — `env.sh` should be checked/moved to Python if it compares `df` output or `UPB_MIN_FREE_GB` in shell arithmetic. |
| `fetch.sh:15-16` | `(( rc == 1 ))`, `(( rc != 0 ))` | `$?` exit code (`0..255`) | **No**. |
| `fetch.sh:21` | `(( ok ))` | Internal `0`/`1` flag (from string `PIPESTATUS == 0`) | **No**. |
| `fetch.sh:23-24` | `awk '{s+=$1} END {print s+0}'` + string `==` | File sizes from peer & local disk | **YES (huge values):** default `OFMT="%.6g"` rounds totals `>= 2^31` (`mawk`) / `>= 10^6` (BSD/POSIX `awk`) to 6 digits, masking truncation. |

**Sites that would benefit most from a small tested Python component:**
1. **CLI pre-flight + step/gate validator (`run_train.sh:12-25` + `guards.sh:17-64,98-108`)**: Combining forbidden-option/abbreviation checking, `--steps` / `--save-every` / `--resume` parsing, integer validation, and gate verification in one Python script eliminates Bash-vs-`argparse` drift as well as shell numeric/regex edge cases.
2. **`fetch.sh:23-25` integrity check**: Exact Python integer byte+file sum (or per-file size/hash manifest) removes `awk` `OFMT` truncation, GNU-only `find -printf`, and silent `find` failure.
3. **`env.sh`'s `upb_need_free`** (if currently shell arithmetic on `df` / `UPB_MIN_FREE_GB`).

---

#### 4. Mutations of guarded behaviour that the shown tests still let pass

**`standalone/guards.sh` & `standalone/run_train.sh` (`tests/test_standalone_guards.py`):**
1. **Delete `upb_guard_donor` from `run_train.sh:36-38`**: `test_standalone_guards.py:151` only tests partial donor env (`UPB_DONOR_LANGUAGE=de`, caught by line 14), never all three donor vars with a missing/bad receipt.
2. **Delete `upb_guard_budget` from `run_train.sh:27`**: No `launcher()` test runs a smoke on a fresh `$RUN` without `UPB_STAGE_ESTIMATE_H` (the `--steps 6` call on line 154 exits 6 on the pre-existing `results.json`).
3. **Delete `--steps=*)` from `run_train.sh:19`**: All `launcher()` calls pass space-separated `--steps N`, never `--steps=N`.
4. **Remove `--pocket-root`, `--donor-dev-manifest`, or `--replay-dev-manifest` from `forbidden` in `guards.sh:99`**: None of these three appear in `test_case_options_the_launcher_sets_cannot_be_overridden_or_abbreviated`.
5. **Remove `".so", ".pyd"` from `guards.sh:55`**: Only `.py` files are created in `test_case_a_trainer_file_unknown_to_the_pinned_list_is_refused`.
6. **Overwrite `gate.txt` directly (delete dated `gate.<ts>.$$.txt` history) in `guards.sh:23`**: `run_gate()` creates a fresh dir per call and only reads `gate.txt`.
7. **Delete `open(out, "w").write(...)` in `upb_guard_donor` (`guards.sh:91`)**: `run_donor()` checks only exit code and `stderr`, never the written receipt file.
8. **Remove `"VERIFIED"` from accepted `licence_status` values (`guards.sh:87`)**: Only `"RECORDED"` and `"TO CONFIRM"` are tested.

**`src/stit/identity.py` (`tests/test_identity.py` diff shown):**
1. **Revert `_threshold()` (`identity.py:131-136`) back to `for t in finite + [math.inf]:` and `return best[1]`**: `test_case_cells_are_json_and_old_pair_cells_are_not_identity` deletes *every* fit-half positive, hitting the early `return None` on line 127 before the loop; and in `test_case_controls_without_tokens_do_not_validate_and_misses_move_the_threshold`, `t = 2.0` (`s = 1.80`) beats `+inf` (`s = 1.00`). Add a fit half with ≥1 weak positive and high-scoring negatives so `+inf` would win under the buggy code.
2. **Change `for t in (tg + tw):` to `for t in tg:` in `joint()` (`identity.py:292`)**: Bad `marked` is only tested on target tokens, never twin tokens.
3. **Change `t["marked"] not in (True, False, 0, 1)` to `isinstance(t["marked"], str)`**: Only `marked="yes"` is tested, never `marked=2` or `marked=0.5`.
4. **Change `except (TypeError, ValueError):` to `except TypeError:` (`identity.py:86`)**: Only `None` posterior is tested, not a non-numeric string like `"bad"`.

**`src/stit/select.py` (`tests/test_select.py` diff shown):**
1. **Delete `stale = 0` on dropped rows (`select.py:235`)**: The dense-pool test has no budget/speaker-cap drops interleaved with requeues (if drops shrink `len(heap)` without resetting `stale`, a valid run can falsely hit `stale > 2 * len(heap) + 10`).
2. **Delete the `stale` guard entirely (`select.py:242-244`)**: No test verifies that a non-progressing heap actually triggers `RuntimeError`.
3. **Replace `math.isfinite(x)` with `not math.isnan(x)` (`select.py:187,193`) and drop `speaker_bonus` validation**: Neither `inf` (on any parameter/quality) nor negative/`nan` `speaker_bonus` is tested.
4. **Remove the `min(1.0 / t, ...)` post-target cap (`select.py:206`)**: As noted in the test's own docstring, the test does not fail if the cap is removed.

*(No test files were included for `experiments/nc1/fetch.sh` or `experiments/nc1/verdicts.py`.)*

---

#### 5. Analysis of `stit.select` gain rounding and progress guard

1. **Can `round(-gain(i), 9)` violate the documented objective for realistic weights?**
   **Yes.** Rounding to a fixed 9 decimal places is an *absolute* quantization step of `1e-9` (half-step `5e-10`), not relative precision:
   - Any positive gain `< 5e-10` rounds to `0.0`, becoming tied with zero-gain rows (`quality=0` or saturated units under `residual=0`) so a smaller `id` selects a zero-gain row over a positive-gain row.
   - Realistic settings reach `1e-8..1e-10`: e.g., `weights="rare"` on a 100k-row corpus (`w ≈ 3e-3`) + post-target `residual=0.02` at high counts (`1/c ≈ 1e-4`) + `duration=15s` gives `gain ≈ 4e-10` (collapsing to `0.0`), and with `quality=0.05` or `other_weight=0.05`/`context_weight=0.2` it happens even earlier. Around `1e-8`, rows differing by ~4% in gain/sec round identically and break ties by `id`.
   - Conversely, two mathematically equal gains differing by `1e-16` floating-point noise that straddle `k*1e-9 + 5e-10` still round to different buckets (`-k*1e-9` vs `-(k+1)*1e-9`), failing to equalize the tie.

2. **Can the progress guard (`stale > 2 * len(heap) + 10`) refuse a valid selection?**
   **No.** During any consecutive streak of requeues, no row is chosen or dropped, so `cnt` and `unit_spk` are unchanged and `bound(i)` is a fixed constant `B[i]` for every row `i`. Once `i` is requeued with `(B[i], key_i, i)`, if it is later popped as heap minimum during the same streak, `(B[i], key_i) <= (heap[0][0], heap[0][1])` holds necessarily, so `(fresh, key_i) > (heap[0][0], heap[0][1])` is `False` and `i` is chosen rather than requeued again. Thus each item in the heap is requeued at most once per streak: `stale <= len(heap) <= 2 * len(heap) + 10` always (and `stale` resets to `0` on drops too, preventing shrinkage from causing a false trigger).

3. **Can the progress guard accept a non-terminating selection?**
   **No.** Every iteration of `while heap:` either permanently removes one item from `heap` (selection or drop, at most `N = len(pool)` times total) or increments `stale` (bounded by `2 * len(heap) + 10` between removals). Total iterations are strictly bounded by `N * (N + 12)`, so non-termination is impossible.

---

### Closing Assessment

**(a) Items verified by reading:**
- `standalone/guards.sh`: 9-digit step-count validation and fixed `UPB_SMOKE_CAP=10`; stage/ledger/age checks in `upb_guard_gate`; forbidden-option & `--steps` abbreviation checks in `upb_guard_args`.
- `standalone/run_train.sh`: finished-run check before any record is written.
- `experiments/nc1/fetch.sh`: `arm`/`name` regex validation and same-filesystem `mktemp -d`.
- `experiments/nc1/verdicts.py`: non-finite/negative/bool validation of table `COUNT_KEYS` and disjointness of `ACQUIRED`/`PARTIAL`/`ABSENT` boundaries.
- `src/stit/select.py`: progress guard soundness (`stale`), retention profile copy fail-closed (`{**PROFILES["retention"]}`), `exclude`/`protect`/`quality` validation.
- `src/stit/identity.py`: `deleted()`/`account` agreement, `mode == ONE_VS_REST` check in `judge()`/`joint()`, consistent `marked` truth values, `floor`/posterior validation, and `_threshold()` finite-return logic (code only; test is still open).

**(b) Items still open:**
- `experiments/nc1/fetch.sh`: unguarded `ssh | tar` and `n_remote=$(...)` under `set -e`/`pipefail` (**High**); `awk` `OFMT` scientific notation & ignored `find` exit status in byte comparison (**High**); missing `ServerAliveInterval`/`ServerAliveCountMax` for mid-transfer stalls (**Medium**); `.fetch_failed_*` missing `.$$` (**Low**).
- `standalone/guards.sh` & `standalone/run_train.sh`: `upb_guard_donor` runs after disk/budget checks in `run_train.sh` and `UPB_DONOR_RECEIPT` is not required on line 14 (**Medium**); `language` check nested under `if dev:` in `upb_guard_donor` (**Medium**); `run_train.sh` integration tests miss deleting `upb_guard_donor`, `upb_guard_budget`, and `--steps=` (**Medium**); `budget_guard`/`donor_receipt` filenames lack `.$$` (**Low**); `upbn/` walk misses sourceless `.pyc` and symlinked subdirs (**Low**).
- `experiments/nc1/verdicts.py`: plan thresholds (`spread`, `acquired_min`, `absent_max`) accept `inf`/`-inf`, booleans, and out-of-range margins (**Medium**); missing `twin_decoded_twin <= twin_read` check (**Low**).
- `src/stit/select.py`: absolute 9-decimal `bound()` rounding distorts small gains and splits half-way ties (**Medium**).
- `src/stit/identity.py` tests: `test_case_cells_are_json_and_old_pair_cells_are_not_identity` does not actually exercise `_threshold()`'s loop (**Medium**).

**(c) Single most important remaining risk:**
In Scope A, **`experiments/nc1/fetch.sh` silently accepting truncated transfers on large directories (`awk` `OFMT` scientific notation / ignored `find` failure) and aborting callers under `set -e`/`pipefail` without quarantining partial temp dirs**; within the training launcher (`guards.sh`/`run_train.sh`) specifically, **`upb_guard_donor` running after disk/budget checks combined with `test_standalone_guards.py` allowing `upb_guard_donor` and `upb_guard_budget` calls to be deleted from `run_train.sh` undetected**.

**(d) Overall verdict for calling the launcher guards closed:**
**GO WITH CHANGES.** The critical Round 2 step-count overflow bypass and finished-run overwrite issues in `standalone/guards.sh` and `standalone/run_train.sh` are closed, with no high/critical bypass remaining in the launcher guards themselves; before calling them fully closed, move `upb_guard_donor` ahead of disk/budget checks (requiring `UPB_DONOR_RECEIPT` on line 14), un-nest the `language` check in `upb_guard_donor`, add `.$$` to the remaining dated guard files, and add `launcher()` tests that fail if `upb_guard_donor`, `upb_guard_budget`, or `--steps=` parsing is removed. *(Separately, `experiments/nc1/fetch.sh` is **NO-GO** until its `set -e`/`pipefail` and `awk` byte-count defects are fixed.)*
