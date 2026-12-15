Confirmed: the `END OF INPUT` marker is visible and all 4 inlined files were received (`standalone/run_generate.sh`, `docs/STANDALONE.md`, `experiments/nc1/run.sh`, `tests/test_nc1_audit_entries.py`).

---

## Independent Implementation & Execution-Safety Review: `standalone/run_generate.sh`

### 1. Concrete Bugs Identified from Source (Measured Facts)

#### Bug 1 — Non-recursive, locale-dependent `upbn` hashing in `standalone_provenance.txt` (Criteria 3, 4)
- **Measured fact (`standalone/run_generate.sh`, final line):**
  ```bash
  sha256sum "$EVAL" "$B"/upbn/*.py "$PAN" "$CKPT"
  ```
- While bundle creation uses `git ls-tree -r` to extract and hash nested `upbn/**/*.py` files into `$B/SHA256SUMS`, the provenance line uses a single-level shell glob `"$B"/upbn/*.py`.
- **Consequences:**
  1. Any nested Python file under `upbn/<subdir>/*.py` is silently omitted from `$OUT/standalone_provenance.txt`.
  2. Glob expansion order depends on `LC_COLLATE` rather than deterministic `LC_ALL=C` byte order.
  3. If a pinned `upbn/` tree ever has no top-level `.py` files, `"$B"/upbn/*.py` expands literally and fails `sha256sum` **after** generation has already completed and written `$OUT/results.json`.

#### Bug 2 — Falsified `languages` provenance whenever `--languages` is passed via `"$@"` (Criteria 4, 5)
- **Measured fact (`standalone/run_generate.sh`, last 6 lines):**
  `LANGS=${UPB_GENERATE_LANGUAGES-kab}` defaults to `kab` and is passed to `$EVAL` **before** `"$@"`:
  ```bash
  --languages "$LANGS" --per-language 100000 "$@"
  ... printf 'languages %s\n' "$LANGS" ...
  ```
- **Measured fact (`experiments/nc1/run.sh`, `preserve` and `gen-lang` cases):**
  - `preserve` does not set `UPB_GENERATE_LANGUAGES` and passes `--languages=` in `"$@"`.
  - `gen-lang` does not set `UPB_GENERATE_LANGUAGES` and passes `--languages "$LANGS"` in `"$@"`.
- **Consequence:** When `experiments/nc1/run.sh` runs `preserve` or `gen-lang` (or any caller overrides `--languages` on the CLI), the evaluator receives the trailing `--languages` override while `standalone_provenance.txt` falsely records `languages kab` (or whatever stale `UPB_GENERATE_LANGUAGES` value was in the environment).

#### Bug 3 — `bundle_valid()` does not verify bundle completeness against `$REV`, `EXPECTED_EVAL_SHA`, or stray `.py` files (Criteria 1, 2, 3)
- **Measured fact (`standalone/run_generate.sh`, `bundle_valid()`):**
  ```bash
  bundle_valid() {
    [[ -s "$B/.complete" && -s "$B/SHA256SUMS" ]] || return 1
    ( cd "$B" && sha256sum -c --quiet SHA256SUMS )
  }
  ```
- `bundle_valid()` only verifies that the subset of files already listed in `$B/SHA256SUMS` match their own recorded checksums. It never verifies:
  1. that the file set in `$B/SHA256SUMS` matches `{eval_upb_native.py}` union all `upbn/**/*.py` in git commit `$REV`;
  2. that `$B/upbn/` contains no stray/extra `.py` files omitted from `SHA256SUMS` (which Python can still import);
  3. that `.complete` matches `evaluator=$EVAL_REV upbn=$REV`;
  4. that `$EVAL` matches `$EXPECTED_EVAL_SHA` before accepting a cached bundle as valid.
- **Consequence:** A stale or partially materialised bundle whose `SHA256SUMS` is internally self-consistent (e.g., an older bundle missing nested `upbn/<subdir>/*.py`, or a bundle with an extra `.py` file dropped into `$B/upbn/`) passes `bundle_valid()` and is **not** recovered. If `$EVAL` inside such a bundle has the wrong SHA, line 54 fails closed rather than recovering the bundle; if a `upbn` file is missing or extra, neither `bundle_valid()` nor the post-block `sha256sum -c` detects it.

#### Bug 4 — Non-atomic bundle replacement, concurrency race, broken-symlink failure, and leaked `$TMP` on error (Criterion 2)
- **Measured fact (`standalone/run_generate.sh`, bundle materialisation block):**
  ```bash
  TMP="$B.tmp.$$.${RANDOM}"
  ...
  if [[ -e "$B" ]]; then
    mv "$B" "${B}.invalid.$(date -u +%Y%m%dT%H%M%SZ).$$.${RANDOM}"
  fi
  mv "$TMP" "$B"
  ```
- **Concrete execution-safety defects:**
  1. **Not atomic when replacing an existing `$B`:** Moving `$B` aside and then moving `$TMP` into `$B` leaves a window where `$B` does not exist.
  2. **Race without locking or `mv -T`:** Under concurrent invocation, if another process creates `$B` between `if [[ -e "$B" ]]` and `mv "$TMP" "$B"`, bare `mv "$TMP" "$B"` moves `$TMP` *inside* `$B/` (`$B/$(basename "$TMP")`) instead of replacing `$B`; conversely, if `$B` appeared just before `if [[ -e "$B" ]]`, the second process moves a valid, in-use `$B` to `.invalid.*`.
  3. **Broken symlink failure:** If `$B` is a dangling symlink, `[[ -e "$B" ]]` is false (needs `[[ -e "$B" || -L "$B" ]]`), so `mv "$TMP" "$B"` fails.
  4. **No cleanup trap for `$TMP`:** Under `set -euo pipefail`, any failure during `git show` or `sha256sum` leaves orphan `$B.tmp.$$.${RANDOM}` directories in `$UPB_RUNTIME/pinned/`.
  5. **Publish-before-verify ordering:** `$TMP` is moved to `$B` (replacing any prior `$B`) **before** `EXPECTED_EVAL_SHA` is checked against `$EVAL`, mutating `$UPB_RUNTIME/pinned/` even when the caller supplied a mismatched `UPB_EVAL_NATIVE_SHA256`.

#### Bug 5 — Unquoted `$FILES` expansion and non-canonical file ordering in `SHA256SUMS` (Criterion 3)
- **Measured fact (`standalone/run_generate.sh`):**
  ```bash
  FILES=$(git -C "$UPB_REPO" ls-tree -r --name-only "$REV" -- upbn/ | awk '$0 ~ /\.py$/ {print}')
  ...
  sha256sum eval_upb_native.py $FILES > SHA256SUMS
  ```
- `$FILES` is unquoted in `sha256sum`, exposing it to `IFS` word-splitting and shell pathname expansion (globbing).
- `git ls-tree -r --name-only` uses git's tree ordering (where directories sort with an implicit trailing `/`) and C-quotes non-ASCII/special paths unless `-z` or `-c core.quotePath=false` is used; it is not piped through `LC_ALL=C sort`.

#### Bug 6 — Post-generation provenance write creates a partial-state trap with `experiments/nc1/run.sh` (Criteria 4, 5)
- **Measured fact (`standalone/run_generate.sh` & `experiments/nc1/run.sh`):**
  - `run_generate.sh` runs `$EVAL` (which writes `$OUT/results.json`) before writing `$OUT/standalone_provenance.txt` (non-atomically via `>`).
  - `experiments/nc1/run.sh` (`read|gen`) skips calling `run_generate.sh` whenever `[[ -s "$D/results.json" ]]` is true.
  - Meanwhile `docs/STANDALONE.md` states: *"Bundle completion and every deployed executable hash are recorded before generation."*
- **Consequence:** If the final provenance command fails or is interrupted after `$EVAL` exits 0, `$OUT/results.json` exists and a retry of `run.sh read|gen` skips regeneration, leaving `$OUT` with a missing or truncated `standalone_provenance.txt`.

---

### 2. Criterion-by-Criterion Assessment

1. **Evaluator and encoder revision/hash enforcement:**
   - **What works (measured):** `REV_REF` and `EVAL_REF` are resolved to full commit SHAs via `git rev-parse --verify "${REF}^{commit}"`; `EXPECTED_EVAL_SHA` is validated as 64 hex chars; a non-default `EVAL_REV` fails closed (`exit 4`) unless `UPB_EVAL_NATIVE_SHA256` is explicitly non-empty; `$EVAL` is checked against `EXPECTED_EVAL_SHA` before running `$UPB_PY`.
   - **Gaps:** `EXPECTED_EVAL_SHA` is checked after publishing `$TMP` to `$B` (Bug 4); `bundle_valid()` does not verify that a pre-existing `$B` matches the expected file set from `$REV` or has no extra `.py` files (Bug 3). Also, `DEFAULT_EVAL=$(git -C "$UPB_REPO" rev-parse --verify "0e369e6^{commit}")` assumes `$UPB_REPO` is not a shallow clone lacking `0e369e6`.
2. **Atomic bundle materialisation and recovery of a stale/invalid bundle:**
   - **What works (measured):** Uses a unique temp directory (`$B.tmp.$$.${RANDOM}`), writes `.complete` only after `sha256sum -c` succeeds inside `$TMP`, and moves an invalid `$B` aside rather than deleting it.
   - **Gaps:** Fails atomicity and recovery requirements due to Bug 3 (self-consistent partial/stale `$B` is never rebuilt) and Bug 4 (unlocked two-step `mv`, missing `mv -T`, broken-symlink hazard, leaked `$TMP`).
3. **Recursive deterministic hashing of all pinned `upbn` Python files:**
   - **What works (measured):** Uses `git ls-tree -r --name-only "$REV" -- upbn/` and `mkdir -p "$TMP/$(dirname "$f")"` to materialise nested `.py` files into `$TMP`.
   - **Gaps:** Fails due to Bug 1 (non-recursive `"$B"/upbn/*.py` in `standalone_provenance.txt`), Bug 3 (cached bundle completeness not checked against git file list), and Bug 5 (unquoted `$FILES` and no `LC_ALL=C sort`). Note also that non-`.py` package data under `upbn/`, if any ever existed, is intentionally excluded by `/\.py$/`.
4. **Language selection and provenance:**
   - **What works (measured):** `LANGS=${UPB_GENERATE_LANGUAGES-kab}` preserves `kab` as the historical default while refusing an explicitly empty `UPB_GENERATE_LANGUAGES=""` with `exit 4`.
   - **Gaps:** Fails due to Bug 2 (false `languages kab` written to `standalone_provenance.txt` on `preserve`/`gen-lang` and any CLI `--languages` override), Bug 1 (non-recursive `upbn` hashes in provenance), and Bug 6 (provenance written non-atomically after `results.json`).
5. **Compatibility with existing budget/queue/evaluator contract:**
   - **What works (measured):** `test -s "$CKPT"`, `test -s "$PAN"`, `test ! -e "$OUT/results.json"`, and `upb_guard_budget` run before bundle materialisation or GPU execution, failing closed with `exit 4`. Existing `run.sh` positional arguments (`OUT CKPT PAN CFG [options...]`) and `UPB_EVAL_UPBN_REV` remain compatible.
   - **Gaps / High-risk compatibility concerns:**
     - Bug 2 breaks provenance accuracy for `experiments/nc1/run.sh`'s `preserve` and `gen-lang` steps.
     - **High-risk unverified `audit_entries.py` contract change (see Section 3):** `tests/test_nc1_audit_entries.py` constructs `standalone_provenance.txt` with `commit abc\nupbn_rev REV\n<EVAL_SHA>  /b/eval_upb_native.py\n...` (no `evaluator_rev`, no `(from ...)` suffix on `upbn_rev`, no `languages` line) and asserts that changing `EVAL_SHA` (`e110835478202977...`) causes `audit_entries.py` to return `FAILED` with `"pinned"` in `problems`.

---

### 3. Measured Facts vs. Hypotheses / Unverified Risks

- **Measured facts (directly observed in the 4 inlined files):**
  - All 6 bugs listed in Section 1 (`"$B"/upbn/*.py`, `--languages` override vs `languages $LANGS`, `bundle_valid()` not checking git file set or stray `.py` files, two-step unlocked `mv` / missing `mv -T` / `-e` symlink check / no `trap`, unquoted `$FILES`, post-`results.json` non-atomic provenance write).
  - `experiments/nc1/run.sh` invokes `run_generate.sh` with `--languages=` (`preserve`) and `--languages "$LANGS"` (`gen-lang`) without setting `UPB_GENERATE_LANGUAGES`.
  - `tests/test_nc1_audit_entries.py` does not test the new `standalone_provenance.txt` header lines (`evaluator_rev`, `upbn_rev ... (from ...)`, `languages`), nested `upbn` paths, or a non-default evaluator SHA-256.
- **Hypotheses / unverified risks (cannot be confirmed from the 4 inlined files alone):**
  - **Hypothesis 1 (`audit_entries.py` incompatibility):** `experiments/nc1/audit_entries.py` may reject runs produced by this script if it (a) parses `upbn_rev` strictly as 2 tokens or compares it to the short `REV` argument, (b) rejects the new `evaluator_rev`/`languages` lines, or (c) hardcodes the historical `e110835478202977...` evaluator SHA and therefore marks every R0 generation using a non-default `UPB_EVAL_NATIVE_REV` as `FAILED`.
  - **Hypothesis 2 (`eval_upb_native.py` CLI semantics):** It is assumed (from `experiments/nc1/run.sh`) that both `0e369e6` and the newer R0 `scripts/eval_upb_native.py` use last-value-wins `argparse` semantics for duplicate `--languages` flags, and accept `--languages=""` for all languages. If the newer evaluator rejects duplicate `--languages` flags or handles `--languages` differently, `preserve` and `gen-lang` will break.
  - **Hypothesis 3 (`upbn/` tree contents & runtime env):** It is unverified whether the R0 `REV` has nested `upbn/<subdir>/*.py` files, non-`.py` data files, or relies on `PYTHONPATH`/`PYTHONSAFEPATH` behavior when importing `$B/upbn`. Note that Python creating `$B/upbn/__pycache__/*.pyc` will not break `sha256sum -c SHA256SUMS`, so any stray-file check added to `bundle_valid()` should check `*.py` only (or run with `PYTHONDONTWRITEBYTECODE=1`).

---

### 4. What Remains Untested / Unverified

1. **Non-inlined dependencies not reviewed:** `standalone/env.sh`, `standalone/guards.sh`, `standalone/budget.py`, `experiments/nc1/audit_entries.py`, and both revisions (`0e369e6` and the target R0 commit) of `scripts/eval_upb_native.py`.
2. **No execution or test runs performed (read-only review):** No shell syntax check (`bash -n`), no pure unit tests of `run_generate.sh` (missing/bad SHA, non-default evaluator without SHA, stale/partial bundle recovery, nested `upbn/sub/mod.py` materialisation & provenance, concurrent materialisation, `preserve`/`gen-lang` `--languages` override provenance, empty `UPB_GENERATE_LANGUAGES=""`), and no `pytest tests/test_nc1_audit_entries.py` against the updated provenance format.
3. **Worker-side validation not performed:** No worker smoke test verifying parity with the default evaluator (`0e369e6`), acceptance by the R0 evaluator's `encoder_identity` check, and `VERIFIED` status from `experiments/nc1/audit_entries.py`.

---

### 5. Minimum Required Fixes Before Re-Review / Deployment

1. **Strengthen `bundle_valid()` and verify before publishing:** Compute the expected `LC_ALL=C`-sorted file list from git (`eval_upb_native.py` + recursive `upbn/**/*.py` at `$REV`) into a bash array (`mapfile -t`), verify `$TMP/eval_upb_native.py` against `$EXPECTED_EVAL_SHA` before moving `$TMP` into place, and have `bundle_valid()` verify: `.complete` content matches `evaluator=$EVAL_REV upbn=$REV`, `SHA256SUMS` lists the exact expected sorted file set, `sha256sum -c --quiet SHA256SUMS` passes, `$EVAL` matches `$EXPECTED_EVAL_SHA`, and no extra `*.py` files exist under `$B/upbn`.
2. **Lock and harden bundle materialisation:** Wrap check-and-materialise in `flock` on a lockfile beside `$B`, re-check `bundle_valid` inside the lock, add a `trap` cleaning up `$TMP` on failure, check `[[ -e "$B" || -L "$B" ]]` when moving aside an invalid `$B`, and use `mv -T "$TMP" "$B"`.
3. **Fix quoting and recursive deterministic provenance:** Quote `"${FILES[@]}"` when generating `SHA256SUMS`, and in `standalone_provenance.txt` hash `$EVAL` plus the exact sorted recursive `upbn/**/*.py` array (not `"$B"/upbn/*.py`), writing via a temp file + `mv`.
4. **Fix `languages` provenance under `"$@"` overrides:** Either parse the effective `--languages` value from `"$@"` (supporting both `--languages VAL` and `--languages=VAL`, and recording `all`/`<empty>` accurately) or refuse conflicting `UPB_GENERATE_LANGUAGES` + `--languages` in `"$@"`, so `standalone_provenance.txt` never records `languages kab` when another language selection ran.
5. **Verify and test `audit_entries.py` compatibility:** Check `experiments/nc1/audit_entries.py` against the new `standalone_provenance.txt` fields and non-default evaluator SHA-256, and add regression tests covering both `run_generate.sh` and `audit_entries.py`.

FAIL
