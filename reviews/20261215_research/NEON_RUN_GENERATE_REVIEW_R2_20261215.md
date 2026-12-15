Confirmed: I see the `END OF INPUT` marker and all 5 inlined files (`standalone/run_generate.sh`, `docs/STANDALONE.md`, `experiments/nc1/run.sh`, `experiments/nc1/audit_entries.py`, `tests/test_nc1_audit_entries.py`).

### Concrete Bugs Found in Source (`standalone/run_generate.sh`)

1. **Blocking — Guaranteed crash under `set -e` when `--languages VALUE` is the first extra argument (`gen-lang` broken)**
   - **Location**: `standalone/run_generate.sh`, lines 77–84 (`((i++))` inside the `--languages)` case under `set -euo pipefail`).
   - **Mechanism**: In Bash, arithmetic evaluation `((i++))` returns the pre-increment value. When `--languages` appears at `EVAL_ARGS[0]` (`i=0`), `((i++))` evaluates to `0`, which has **exit status 1**. Under `set -e`, the script exits immediately with code 1 and no error message before writing provenance or invoking the evaluator.
   - **Direct caller impact**: `experiments/nc1/run.sh` (`gen-lang`, line 63) invokes `run_generate.sh "$D" "$CK" "$PAN" "$CFG" --languages "$LANGS" --seed 29 ...`, placing `--languages` at `i=0` on every call.
   - **Fix**: Replace `((i++))` with `i=$((i + 1))` (or `((++i))`).

2. **Blocking — Missing `mkdir -p "$(dirname "$B")"` before lock acquisition**
   - **Location**: `standalone/run_generate.sh`, lines 23 and 43 (`B="$UPB_RUNTIME/pinned/eval_${EVAL_REV}_upbn_$REV"` followed by `exec {LOCK_FD}>"$B.lock"`).
   - **Mechanism**: `$UPB_RUNTIME/pinned` is never created before opening `"$B.lock"` (`mkdir -p "$TMP/upbn"` only happens later on line 54). In any fresh runtime root or isolated test directory where `$UPB_RUNTIME/pinned` does not already exist, `exec {LOCK_FD}>"$B.lock"` fails immediately with `No such file or directory`.
   - **Fix**: Add `mkdir -p "$(dirname "$B")"` before `exec {LOCK_FD}>"$B.lock"`.

3. **Execution-safety defect — `INT`/`TERM` trap does not terminate the script**
   - **Location**: `standalone/run_generate.sh`, lines 46–50 (`trap cleanup_tmp EXIT INT TERM`, where `cleanup_tmp` executes `mv -T ... || true` and returns 0 without exiting).
   - **Mechanism**: In Bash, trapping `INT`/`TERM` with a handler that returns 0 suppresses default signal termination. If `SIGTERM` or `SIGINT` arrives while `set -e` is disabled (e.g., inside `if ! bundle_valid`) or between commands, the script cleans up `$TMP` and continues executing instead of aborting.
   - **Fix**: Keep `cleanup_tmp` on `EXIT`, and handle `INT`/`TERM` by cleaning up and exiting `130`/`143` (or resetting the signal trap and re-raising).

4. **Contract defect — `$OUT` is created before budget guard and preflight validation**
   - **Location**: `standalone/run_generate.sh`, lines 9–10 (`mkdir -p "$OUT"` runs before `upb_guard_budget`, hash/revision checks, `flock` check, and `--languages` validation).
   - **Impact**: Violates the documented refusal contract in `docs/STANDALONE.md` ("5 of 5 refused, nothing created"). Additionally, `experiments/nc1/run.sh` (`read|gen`) moves any existing `$D` without `results.json` to `$D.failed_<ts>` on retry, which causes `experiments/nc1/audit_entries.py` to record `set_aside_attempts` and downgrade a subsequent valid run from `VERIFIED` to `UNVERIFIED`.
   - **Fix**: Defer `mkdir -p "$OUT"` until after `upb_guard_budget`, bundle validation/materialisation, and `--languages` parsing succeed (creating only `$(dirname "$OUT")` earlier if required by `upb_guard_budget`).

5. **Minor / Defense-in-depth issues**
   - **Leaked lock FD**: `flock -u "$LOCK_FD"` (line 72) unlocks the descriptor but never closes it (`exec {LOCK_FD}>&-`), so `"$UPB_PY" "$EVAL"` inherits the open lock FD.
   - **Self-consistent vs. git-anchored verification of reused `upbn/` files**: `bundle_valid()` checks `eval_upb_native.py` against `$EXPECTED_EVAL_SHA`, and checks `upbn/**/*.py` against `$B/SHA256SUMS` plus filename equality against `git ls-tree`. It recovers partial writes, missing/extra `.py` files, pre-fix bundles lacking `.complete`/`SHA256SUMS`, and single-file corruption, but would not detect a pre-existing bundle whose `upbn/**/*.py` and `SHA256SUMS` were both modified together.
   - **Symlinks inside `upbn/`**: `find upbn -type f -name '*.py'` (line 31) ignores symlinks; using `\( -type f -o -type l \)` closes that gap.
   - **Unchecked process substitution exit status**: `mapfile -t UPBN_FILES < <(git ...)` (line 24) does not propagate `git ls-tree` failures under `set -e` (partially mitigated by `rev-parse --verify` and the non-empty check on line 25). Also `(( ${#UPBN_FILES[@]} > 0 ))` is safer under `set -u` across Bash versions than `[[ -n "${UPBN_FILES[*]}" ]]`.
   - **Untrapped `PROV_TMP` on failure**: Line 73 clears the trap before writing `$PROV_TMP` (lines 88–95), leaving a temp file on write failure (though `standalone_provenance.txt` itself remains atomic via `mv -T`).
   - **Inconsistent refusal exit code**: A hash mismatch on `eval_upb_native.py` during materialisation (line 56) exits `1` from `sha256sum -c`, whereas explicit refusals exit `4`.

---

### Five-Area Assessment

1. **Evaluator and encoder revision/hash enforcement**
   - Both `UPB_EVAL_UPBN_REV` (default `e58f996`) and `UPB_EVAL_NATIVE_REV` (default `0e369e6`) are resolved to full commit SHAs via `git rev-parse --verify "${REF}^{commit}"`, and all bundle files are extracted from git objects (`git show`), preventing dirty working-tree leakage.
   - `UPB_EVAL_NATIVE_SHA256` is validated as 64 hex chars, required for any non-default `EVAL_REV`, and enforced on both materialisation and reuse.
   - Gap: reused-bundle `upbn/**/*.py` content hashes are checked against `$B/SHA256SUMS`, not re-verified against git `$REV`.

2. **Atomic bundle materialisation and stale/invalid bundle recovery**
   - Materialisation builds into a unique same-filesystem staging directory `$TMP="$B.tmp.$$.${RANDOM}"`, writes `SHA256SUMS` and `.complete`, validates the file set, moves any invalid/stale `$B` aside via `mv -T` (preserving the move-aside rule), and promotes `$TMP` with `mv -T "$TMP" "$B"` under an exclusive `flock`.
   - Fails cleanly on fresh runtime roots due to Bug #2 (missing `mkdir -p "$(dirname "$B")"`), and signal interruption during build is unsafe due to Bug #3.
   - Note: replacing an invalid `$B` is a two-step move (`$B -> $B.invalid...`, then `$TMP -> $B`), which is safe across cooperating `run_generate.sh` instances because all callers hold `"$B.lock"` during `bundle_valid` and recovery, and a valid bundle is never moved aside while another process runs from it.

3. **Recursive deterministic hashing of all pinned `upbn` Python files**
   - `git ls-tree -r --name-only "$REV" -- upbn/ | LC_ALL=C sort | awk '$0 ~ /\.py$/ {print}'` recursively enumerates all `.py` files under `upbn/` in deterministic `LC_ALL=C` order.
   - Both `SHA256SUMS` and `standalone_provenance.txt` hash `eval_upb_native.py` followed by `"${UPBN_FILES[@]/#/$B/}"` in that deterministic order.
   - Downstream note: `experiments/nc1/audit_entries.py` line 131 stores `c["encoder_files_sha256"]` keyed by `os.path.basename(k)`, so nested `upbn/**/*.py` files sharing a basename (e.g., multiple `__init__.py`) will collide in the audit summary dict (not a failure in `run_generate.sh`, which writes full paths).

4. **Language selection and provenance**
   - Default `LANGS=${UPB_GENERATE_LANGUAGES-kab}` preserves `kab` when unset and supports explicit empty `UPB_GENERATE_LANGUAGES=""` (`<all>`).
   - `--languages=` (used by `preserve` in `experiments/nc1/run.sh`) works and records `languages <all>`.
   - **Broken**: `--languages VALUE` at `EVAL_ARGS[0]` (used by `gen-lang` in `experiments/nc1/run.sh`) crashes on `((i++))` (Bug #1).
   - Provenance writes `commit`, `evaluator_rev`, `upbn_rev <REV_REF> (resolved <REV>)`, `languages`, and SHA-256 sums for evaluator, all recursive `upbn/**/*.py`, panel, and checkpoint atomically via `mv -T`. Placing `$REV_REF` as token 2 on `upbn_rev` matches `audit_entries.py`'s `line.split()[1]` parser.

5. **Compatibility with budget / queue / evaluator contract**
   - Sources `env.sh` and `guards.sh` and invokes `upb_guard_budget`, but creates `$OUT` beforehand (Bug #4).
   - `standalone_provenance.txt` format is compatible with `experiments/nc1/audit_entries.py` for default evaluator `0e369e6` (`e110835478202977...`); note that `audit_entries.py` line 169 hardcodes the `e110835478202977` prefix, so any future non-default `UPB_EVAL_NATIVE_REV` would require a corresponding update to `audit_entries.py`.
   - Depends on GNU userland (`flock`, `sha256sum`, `mv -T`, GNU `find -printf`) and Bash 4+ (`mapfile`, `{LOCK_FD}`), which matches Linux DGX workers.

---

### Measured Facts vs. Hypotheses

- **Measured facts (directly observed in the 5 inlined files)**:
  - `standalone/run_generate.sh` runs under `set -euo pipefail`, calls `mkdir -p "$OUT"` on line 9 before `upb_guard_budget` on line 10, opens `"$B.lock"` on line 43 without creating `$(dirname "$B")`, traps `EXIT INT TERM` with a 0-returning handler on lines 46–50, never closes `$LOCK_FD`, and executes `((i++))` on line 81 inside the `--languages)` branch.
  - `experiments/nc1/run.sh` passes `--languages "$LANGS"` as the first extra argument (`EVAL_ARGS[0]`) in `gen-lang` (line 63), and `--languages=` in `preserve` (line 55).
  - `experiments/nc1/audit_entries.py` parses `upbn_rev` via `line.split()[1]` (line 128), indexes `encoder_files_sha256` by `os.path.basename(k)` (line 131), hardcodes evaluator SHA prefix `e110835478202977` (line 169), and downgrades runs to `UNVERIFIED` when `.failed_*` set-aside directories exist (lines 183–185).
  - `tests/test_nc1_audit_entries.py` only tests `audit_entries.py` against synthetic Python fixtures; it contains no tests exercising `standalone/run_generate.sh`.
- **Hypotheses / assumptions not directly verified from the inlined bundle**:
  - `standalone/env.sh`, `standalone/guards.sh`, `standalone/budget.py`, and `scripts/eval_upb_native.py` are not inlined; their exact contracts (e.g., `upb_commit`, `upb_guard_budget` directory creation, and `eval_upb_native.py` CLI parsing of repeated `--seed` / `--languages` / `--per-language`) are inferred from `docs/STANDALONE.md` and `experiments/nc1/run.sh`.
  - Worker environment details (GNU coreutils/findutils versions, Bash version, pre-existence of `$UPB_RUNTIME/pinned`) are not directly observed here.

---

### What Remains Untested

- **No automated tests for `standalone/run_generate.sh`** were included in this review bundle. Before re-review or deployment, pure shell/subprocess tests (against a temporary git repo and stubbed `env.sh`/`guards.sh`/`$UPB_PY`) should explicitly verify:
  1. `gen-lang`-style invocation with `--languages fr` at `EVAL_ARGS[0]` (regression test that fails on the current `((i++))` bug).
  2. First-run materialisation in a fresh `$UPB_RUNTIME` where `$UPB_RUNTIME/pinned` does not yet exist (regression test that fails on the current missing `mkdir -p` bug).
  3. Refusal paths (failing `upb_guard_budget`, bad/missing `UPB_EVAL_NATIVE_SHA256`, missing `--languages` value) leave no `$OUT` directory created.
  4. Recovery from stale/corrupt bundles: missing `.complete`, mismatched `.complete`, missing nested `upbn/sub/mod.py`, extra stray `upbn/extra.py`, symlinked `.py`, and corrupted `eval_upb_native.py` or `upbn/*.py`.
  5. Concurrent invocations racing on a missing or invalid `$B` under `flock`.
  6. `SIGINT`/`SIGTERM` mid-materialisation moves `$TMP` aside and exits non-zero without invoking `$UPB_PY`.
  7. End-to-end compatibility of generated `standalone_provenance.txt` (including nested `upbn/**/*.py`) with `experiments/nc1/audit_entries.py` and real worker GPU generation on a 1-entry canary.

FAIL
