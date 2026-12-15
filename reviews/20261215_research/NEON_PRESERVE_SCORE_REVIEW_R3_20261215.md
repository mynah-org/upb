Confirmed: I can see the `END OF INPUT` marker and the file count (`2`: `preserve_score.sh`, `run.sh`).

### Scope & Review Method
Static read-only review of the two inlined files (`preserve_score.sh` and `run.sh`). No commands were run, no files were modified, and external dependencies (`env.sh`, `fetch.sh`, `cpu.sh`, `prepare_recognition_input.py`, `score_recognition.py`, queue runner scripts) were not inlined and are treated as unverified boundaries.

---

### Checklist Evaluation (Measured Facts from Inlined Source)

1. **Non-zero scorer/preparation exits propagate to the queue — PASS**
   - `preserve_score.sh` runs under `set -euo pipefail`.
   - Preparation (`"$UPB_STAGE/cpu.sh" "$PREP" ... || ! valid_input_json "$PREP_OUT"`) and scoring (`"$UPB_STAGE/cpu.sh" "$SCORE" ... || ! valid_score_json "$SCORE_OUT" "$O/recognition_input.json"`) both route any non-zero exit or validation failure through `fail`, setting `FAILED=1` and skipping artifact commit.
   - Lock contention (`flock -n 9`), fetch failure (`upb_fetch`), missing `results.json`, invalid/duplicate arguments, reference validation failures, and commit (`mv`) failures also set `FAILED=1`.
   - Unexpected failures in `mkdir`, `exec 9>`, `mktemp`, `sha256sum` (for `INP_SHA`/`RES_SHA`), or `printf` abort non-zero via `set -e`.
   - At exit: empty `DIRS` exits `4`; otherwise the Python table printer runs with `|| pyrc=$?`, and the final statement `(( FAILED == 0 && pyrc == 0 ))` returns exit code `1` whenever either `FAILED != 0` or `pyrc != 0`.

2. **Partial scorer output cannot be accepted as complete — PASS**
   - Both `prepare_recognition_input.py` and `score_recognition.py` write into a fresh per-run staging directory (`STAGE_DIR=$(mktemp -d "$O/.score-stage.XXXXXX")`), never directly into `$O/recognition.json`.
   - `$O/recognition.json` is committed via same-filesystem atomic `mv -f` only after `score_recognition.py` exits `0` **and** `valid_score_json` succeeds.
   - `valid_score_json` verifies valid JSON, dict `by_condition_language` and `real_speech_floor`, non-empty expected language set from `recognition_input.json` for `$COND`, and that every expected language has a finite non-boolean numeric `per` under `$COND`.
   - Any pre-existing `$O/recognition.json` that fails the full reuse check is moved aside to `$O/recognition.partial.<UTC>.<PID>` (preserving evidence) and `$O/recognition.complete` is removed before re-running.

3. **Valid prior results are reusable only with an explicit completion marker — PASS**
   - For `ARM` and `NAME@GEN_DIR` entries, reuse requires all of:
     - non-empty `recognition.json`, `recognition_input.json`, `recognition.complete`, and `source_hashes.sha256`;
     - byte-exact `cmp -s` match of `sha256sum "$PREP" "$SCORE" "$G/results.json"` against `$O/source_hashes.sha256`;
     - exact full-line `grep -Fqx` matches in `$O/recognition.complete` for `condition`, `ctc_snapshot`, `max_real_per`, `input_sha256`, and `results_sha256`;
     - passing `valid_input_json` and `valid_score_json`.
   - `$O/recognition.complete` is written to a temp file inside `$O` and committed last via atomic `mv -f`.
   - `NAME=DIR` (external reference mode) intentionally does not require `recognition.complete` (for historical campaign readouts) but still enforces `valid_input_json` and `valid_score_json`.

4. **Temporary files, traps, quoting, and repeated ARM arguments are safe — PASS**
   - **Temp files & traps:** `HASH_TMP`, `STAGE_DIR`, and `COMPLETE_TMP` are created via `mktemp` inside `$O` (same filesystem for atomic rename), recorded in `TMP_FILES`, and removed in `cleanup_tmp` on `EXIT` (`INT` -> `exit 130`, `TERM` -> `exit 143`). `${TMP_FILES[@]+"${TMP_FILES[@]}"}` and `rm -rf -- "$f" || true` are `set -euo pipefail`-safe and preserve the script's exit code.
   - **Concurrency:** Per-directory non-blocking lock (`exec 9>"$O/.score.lock"` + `flock -n 9`) prevents concurrent writes to the same `$O`; `9>&-` prevents `upb_fetch` and `cpu.sh` child processes from inheriting the lock FD, and FD 9 is unlocked/closed on every loop exit path (and automatically on abrupt exit).
   - **Quoting & input validation:** Expansions are properly quoted. `$NAME` and `$ARM` are validated against `^[A-Za-z0-9][A-Za-z0-9._-]*$` *before* indexing `SEEN_NAMES[...]`, preventing path traversal and bash associative-array subscript injection. `dirname -- "$G"` guards against leading-dash paths.
   - **Repeated arguments:** `SEEN_NAMES` rejects duplicate names across all three forms (`ARM`, `NAME=DIR`, `NAME@GEN_DIR`), setting `FAILED=1` instead of silently clobbering `rows[name]` in the Python table printer. Output directories cannot collide across distinct names (`$X/$ARM/preserve` vs `$(dirname -- "$G")/${ARM}_preserve`).

5. **Compatibility with documented output contract and queue full-chain use — PASS**
   - Preserves CLI forms (`ARM`, `NAME=DIR`, `NAME@GEN_DIR`), `$X/$ARM/gen_pv` input path (matching `run.sh preserve`), `CFG=2` / `upb_true_cfg2` default condition, `ARM` regex (`^[A-Za-z0-9][A-Za-z0-9._-]*$`, matching `run.sh` including `*-EMA` arms), and the stdout table format.
   - `run.sh` is compatible: `run.sh preserve` writes `$X/$ARM/gen_pv`, `run.sh retain` globs `$D/gen_*` (and skips `*.partial_*`) without touching `$D/preserve`, and `run.sh` itself uses `( step "$@" ) > "$LOG" 2>&1; rc=$?` with `set -e` inside `step()` so step exit codes propagate cleanly to `RESULT.json`.

---

### Hypotheses / Unverified External Boundaries
1. **`fetch.sh` under suppressed `set -e`:** Calling `if ! upb_fetch "$ARM" gen_pv 9>&-; then` disables `set -e` inside the sourced shell function `upb_fetch`. If `fetch.sh` relies on `set -e` rather than explicit error returns and fails mid-transfer after copying `results.json` (e.g., partial audio copy), `upb_fetch` could return `0` and pass the `-s "$G/results.json"` check. *(Unverified: `fetch.sh` not inlined.)*
2. **Strict language completeness vs. `score_recognition.py` and historical `NAME=DIR` references:** `valid_score_json` now fails closed if any language present in `recognition_input.json` for `$COND` has `per: null` or is omitted from `by_condition_language`. If `score_recognition.py` intentionally emits `null` or omits a language when real-speech PER exceeds `--max-real-per 0.40` (or if a historical `NAME=DIR` campaign readout has a missing/null language), this change will reject it rather than printing `nan`. *(Desirable for `panel_test8`, but unverified against `score_recognition.py` and existing reference readouts.)*
3. **Full-chain queue integration & `retain` ordering:** `run.sh` does not contain a `preserve-score` step; queue integration depends on external queue definitions invoking `preserve_score.sh` and honoring its exit code, and running `preserve_score.sh` before `run.sh retain` (unless `prepare_recognition_input.py`/`score_recognition.py` read FLAC after `--remove-wav`). *(Unverified: queue specs and scorer scripts not inlined.)*

---

### Residual Risks & Non-Blocking Hardening Notes
1. **Partial stdout table on partial multi-arm failure (Low/Medium operational risk):** When multiple arguments are passed (e.g., `REF=DIR ARM1`) and `REF` succeeds while `ARM1` fails, `preserve_score.sh` prints a table containing only `REF` before exiting `1`. Queue runners checking exit status fail closed, but any ad-hoc consumer parsing stdout without checking exit code would see an incomplete table.
2. **Unvalidated `real_speech_floor` entries & per-language item counts (Low risk):** `valid_score_json` checks only that `real_speech_floor` is a dict (not that its values are dicts with numeric `per`) and checks language-level presence rather than per-language item counts. A malformed `real_speech_floor` value would still fail closed in the table printer (`pyrc=1`), but only *after* committing `recognition.json` and `recognition.complete`.
3. **Environment leakage & exit-code collapse on `pyrc` (Low risk):** `pyrc` is not initialized to `0` at startup (a pre-set exported `pyrc` env var would persist if the table printer succeeded), and `(( FAILED == 0 && pyrc == 0 ))` collapses distinct non-zero Python exit codes (e.g., `5`) to `1`.
4. **Failure-state hygiene (Low risk):** `source_hashes.sha256` and `recognition_input.json` are committed before `score_recognition.py` completes, and `rm -f "$O/recognition.complete"` runs after `mv "$O/recognition.json"`. Neither allows false reuse (which requires both `recognition.json` and `recognition.complete`), though removing `recognition.complete` before `mv` and staging `source_hashes.sha256` until final commit would leave cleaner failure states.
5. **Minor provenance & shell hardening (Low risk):**
   - `CTC=$(find ... -print -quit)` is filesystem-order dependent if multiple snapshot directories ever exist under the HF cache.
   - `source_hashes.sha256` hashes `$PREP`, `$SCORE`, and `$G/results.json`, not audio payloads or `cpu.sh` (relies on generation immutability).
   - `mv`, `rm`, `mkdir`, `sha256sum`, and `cmp` omit `--` (relevant only if a `NAME@GEN_DIR` path starts with `-`).
   - `STAGE_DIR`s accumulate until script `EXIT` rather than being removed at the end of each loop iteration; `declare -A` requires Bash >= 4 (standard on Linux workers, not macOS stock `/bin/bash`).

---

### Verdict: **PASS**

The proposed `preserve_score.sh` fixes silent scorer/preparation failures and stale/partial artifact reuse cleanly, with atomic staged commits, explicit completion-marker verification, safe locking/traps/quoting, and duplicate-argument rejection, without regressions against `run.sh` or the documented contract. None of the residual risks above is blocking; the unverified external boundaries (`fetch.sh`, `score_recognition.py` behavior on `null`/filtered languages, and live worker/queue execution tests) should be covered by targeted pure/worker regression tests before treating the fix as verified in the ledger. This is an independent static review only, not an implementation test or owner authorization.

