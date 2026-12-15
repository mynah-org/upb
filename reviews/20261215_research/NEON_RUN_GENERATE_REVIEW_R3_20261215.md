I can see the `END OF INPUT` marker and confirm all 5 inlined files (`standalone/run_generate.sh`, `docs/STANDALONE.md`, `experiments/nc1/run.sh`, `experiments/nc1/audit_entries.py`, `tests/test_nc1_audit_entries.py`).

## 1. Measured Facts (Static Re-check of Previously Blocking Issues)

All findings below are established by direct inspection of the 5 inlined files (no commands executed, no files modified):

1. **`set -e` arithmetic parsing — RESOLVED**
   - Inside the `--languages` argument loop, the index advance now uses `i=$((i + 1))` rather than `((i++))`, so advancing from `i=0` (e.g. `experiments/nc1/run.sh` `gen-lang`, where `--languages` is the first extra argument) always exits `0` and cannot trip `set -e`.
   - The bounds check `((i+1 < ${#EVAL_ARGS[@]})) || { ... exit 4; }` is on the LHS of `||`, `if (( ! LANG_OVERRIDE ))` is an `if` condition, and `for ((i=0; i<${#EVAL_ARGS[@]}; i++))` arithmetic clauses do not trigger `set -e` on zero evaluation.
   - `EVAL_ARGS` is guaranteed non-empty before `"${EVAL_ARGS[@]}"` expansion (either `LANG_OVERRIDE=1` from at least one CLI arg, or `EVAL_ARGS+=(--languages "$LANGS")` appended).

2. **Fresh runtime lock directory — RESOLVED**
   - `mkdir -p "$(dirname "$B")"` now runs before `exec {LOCK_FD}>"$B.lock"` and `flock "$LOCK_FD"`, so `$UPB_RUNTIME/pinned` is created prior to opening the lock file on a fresh runtime tree.
   - `command -v flock` is checked fail-closed (`exit 4`) before directory/lock setup.

3. **Signal termination and temporary cleanup — RESOLVED**
   - `on_signal()` calls `cleanup_tmp` and exits with `130` (`INT`) or `143` (`TERM`).
   - `cleanup_tmp()` checks `[[ -n "$TMP" && ( -e "$TMP" || -L "$TMP" ) ]]` and moves `$TMP` aside with `mv -T "$TMP" "${TMP}.failed.<UTC>.$$.${RANDOM}" || true`. Because the path no longer exists after the move, the subsequent `EXIT` trap invocation on `exit "$rc"` is idempotent.
   - After atomic promotion (`mv -T "$TMP" "$B"`), `TMP=` clears the variable before `trap - EXIT INT TERM` and lock release (`flock -u "$LOCK_FD"; exec {LOCK_FD}>&-`). If a signal arrived between `mv -T "$TMP" "$B"` and `TMP=`, `$TMP` no longer exists, so `$B` cannot be disturbed.
   - Any pre-existing invalid `$B` (file, directory, or symlink) is moved aside via `mv -T "$B" "${B}.invalid.<UTC>.$$.${RANDOM}"` before promoting `$TMP`.

4. **Output creation / refusal order — RESOLVED**
   - Execution order is strictly: input/non-overwrite checks (`test -s "$CKPT"; test -s "$PAN"; test ! -e "$OUT/results.json"`) → `upb_guard_budget` (`exit 4`) → git commit resolution and `UPB_EVAL_NATIVE_SHA256` format/requirement checks (`exit 4`) → `UPBN_LIST` non-empty check (`exit 4`) → bundle lock, materialization, and final `bundle_valid && bundle_content_valid "$B"` check (`exit 4`) → `--languages` argument parsing (`exit 4` if missing value) → only then `mkdir -p "$OUT"` and atomic provenance write (`PROV_TMP` → `mv -T`).
   - No `$OUT` directory or provenance file is created on any pre-flight, budget, revision, hash, bundle, or CLI-language refusal.

5. **Exact recursive file-set and content verification against git — RESOLVED**
   - `UPBN_LIST` is collected recursively via `git -C "$UPB_REPO" ls-tree -r --name-only "$REV" -- upbn/ | LC_ALL=C sort | awk '$0 ~ /\.py$/ {print}'`.
   - Materialization creates intermediate directories (`mkdir -p "$TMP/$(dirname "$f")"`) and extracts each blob via `git show "$REV:$f"`.
   - `bundle_file_set_valid` rejects `.py` symlinks under `upbn/`, checks exact sorted equality of `SHA256SUMS` paths against `{eval_upb_native.py} ∪ UPBN_FILES` (without deduplicating `SHA256SUMS`), and checks exact sorted equality of recursive regular `.py` files (`find upbn -type f -name '*.py' -printf '%p\n'`) against `UPBN_FILES`.
   - `bundle_content_valid` hashes every `f` in `UPBN_FILES` from `git show "$REV:$f"` and compares against `sha256sum "$root/$f"`, enforced on both freshly materialized `$TMP` and final `$B` before releasing the lock.
   - `eval_upb_native.py` is checked against `EXPECTED_EVAL_SHA` during materialization and in `bundle_valid`, and non-default `EVAL_REV` requires explicit 64-hex `UPB_EVAL_NATIVE_SHA256`.

6. **Provenance compatibility with `experiments/nc1/audit_entries.py` — VERIFIED COMPATIBLE**
   - `standalone_provenance.txt` is written atomically via `PROV_TMP` + `mv -T`.
   - `upbn_rev %s (resolved %s)` puts `$REV_REF` in `line.split()[1]`, matching `audit_entries.py`'s exact equality check `c.get("bundle_revision_recorded") != rev` when `experiments/nc1/run.sh` passes a short hash (e.g., `16ceef2`, `e58f996`), while also recording the 40-char `$REV`. Because the line has 4 whitespace tokens, it is ignored by `audit_entries.py`'s `len(p) == 2` hash-map loop.
   - `evaluator_rev %s (from %s)` also has 4 tokens and does not pollute `ph`.
   - `languages %s` uses `<all>` when empty so the line is always well-formed.
   - `sha256sum "$EVAL" "${UPBN_FILES[@]/#/$B/}" "$PAN" "$CKPT"` populates `ph` with `$B/eval_upb_native.py` (matched by `k.endswith("eval_upb_native.py")`, matching the pinned `e110835478202977` prefix for default `0e369e6`), all `$B/upbn/.../*.py` files (matched by `"/upbn/" in k`), `$PAN` (`ph.get(panel)`), and `$CKPT` (`ph.get(ck)`).

7. **Effective language selection — RESOLVED**
   - `LANGS=${UPB_GENERATE_LANGUAGES-kab}` distinguishes unset (`kab` historical default) from explicit empty string (`""`, recorded as `<all>`).
   - CLI scan handles both `--languages VAL` and `--languages=VAL` (including `--languages=` as used by `experiments/nc1/run.sh` `preserve`), refuses trailing `--languages` without a value (`exit 4`), applies last-flag-wins, and only appends `--languages "$LANGS"` when no CLI override was present.

8. **Queue and budget compatibility — VERIFIED COMPATIBLE**
   - `upb_guard_budget "$(dirname "$OUT")/guards_$(basename "$OUT")" || exit 4` matches `experiments/nc1/run.sh` (`read|gen`, `preserve`, `gen-lang`, `export-parity`), keeps guard records outside `$OUT`, and uses a `guards_*` prefix that does not collide with `retain`'s `"$D"/gen_*` glob or `audit_entries.py`'s `gen_${pn}.failed_*` / `gen_${pn}.partial_*` scan.
   - Non-zero refusals (`exit 4`) propagate cleanly through `experiments/nc1/run.sh` to `status: "FAILED"` in `RESULT.json`.

---

## 2. Unverified Worker-Only Behavior & Out-of-Bundle Dependencies

The following cannot be verified from this read-only static review and require worker-side validation before claiming runtime/GPU verification:

- **Not inlined in this bundle:** `standalone/env.sh`, `standalone/guards.sh` (including whether `upb_guard_budget` creates `$(dirname "$OUT")/guards_$(basename "$OUT")` on refusal or requires `$(dirname "$OUT")` to pre-exist), `standalone/budget.py`, and `scripts/eval_upb_native.py` (including its `argparse` behavior for `--languages ""` vs `--languages=`, repeated `--seed`, and internal contract checks).
- **Worker OS/tooling execution:** Actual execution on the Ubuntu/Linux DGX workers with GNU `flock`, GNU `find -printf`, GNU `mv -T`, GNU `sha256sum`, and Bash >= 4.1 (`mapfile`, `exec {LOCK_FD}>`).
- **Live concurrency, signal, and audit integration:** Two simultaneous invocations racing on `$B.lock` on a fresh `$UPB_RUNTIME/pinned`, real `SIGINT`/`SIGTERM` interruption mid-materialization, end-to-end execution of `audit_entries.py` against a `standalone_provenance.txt` written by this revision, and worker GPU generation parity.

---

## 3. Remaining Nonblocking Risks

1. **Tampered-bundle-with-rewritten-`SHA256SUMS` asymmetry:** If an existing `$B` has modified `upbn/*.py` files *and* a rewritten `SHA256SUMS` matching them, `if ! bundle_valid` is skipped and the final `bundle_valid && bundle_content_valid "$B"` refuses (`exit 4`) rather than quarantining `$B` and re-materializing. This is fail-closed (safe), though gating materialization on `if ! (bundle_valid && bundle_content_valid "$B"); then` would make recovery uniform.
2. **Evaluator git-blob recheck on reuse:** `bundle_content_valid` re-hashes every `upbn/*.py` against `git show "$REV:$f"`, whereas `eval_upb_native.py` is checked on reuse only against `EXPECTED_EVAL_SHA` in `bundle_valid` (not against `git show "$EVAL_REV:scripts/eval_upb_native.py"`). Because `EXPECTED_EVAL_SHA` already pins the exact evaluator bytes, this is nonblocking.
3. **Symlinked directories / top-level stray `.py` files in `$B`:** `find upbn -type l -name '*.py'` catches symlinked `.py` files, not a symlinked subdirectory under `upbn/` (e.g., `upbn/extra_pkg`) or an unexpected top-level `$B/*.py` alongside `eval_upb_native.py`. Changing the symlink check to `find upbn -type l` would tighten this without affecting `__pycache__/*.pyc`.
4. **`bundle_content_valid` under disabled `set -e`:** Because `bundle_content_valid` runs on the LHS of `||`, `want=$(git -C "$UPB_REPO" show "$REV:$f" | sha256sum | awk '{print $1}')` does not abort if `git show` fails; an explicit `|| return 1` on both `want=` and `got=` would prevent an empty-output hash from ever matching a 0-byte file on disk.
5. **Untrapped `PROV_TMP` and `SIGHUP`:** `trap - EXIT INT TERM` runs before `PROV_TMP` is written, so an interruption while hashing a large checkpoint can leave a `.tmp.*` file in `$OUT` (does not corrupt `standalone_provenance.txt` or `results.json`); similarly, `SIGHUP` is not trapped during bundle materialization.
6. **Path-character assumptions and minor exit/symlink edges:** `${UPBN_FILES[@]/#/$B/}` assumes `$UPB_RUNTIME` has no `&` or `\` (Bash 5.2 `patsub_replacement`), `awk '{print $2}' SHA256SUMS` assumes no whitespace in `upbn/*.py` paths, `test ! -e "$OUT/results.json"` ignores a broken symlink, and a hash mismatch during materialization exits `1` (from `sha256sum`) rather than `4`.
7. **Test fixture drift in `tests/test_nc1_audit_entries.py`:** `world()` still writes the older 2-token `upbn_rev REV` line and omits `evaluator_rev ... (from ...)` and `languages ...`; adding a regression test with the exact provenance header emitted by this `standalone/run_generate.sh` would lock in `audit_entries.py` compatibility.

Verdict: PASS
