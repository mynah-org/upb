Confirmed: I see the `END OF INPUT` marker and 1 inlined file (`run_generate.sh`).

### Concrete Bugs Identified in `run_generate.sh` (Measured Facts from Source)

1. **Blocking — Fail-open SHA check when `UPB_EVAL_NATIVE_SHA256` is set alongside the default evaluator (lines 32–36):**
   - Lines 32–36 use `if [[ "$EVAL_REV" == "$DEFAULT_EVAL" ]]; then ... elif [[ -n "${UPB_EVAL_NATIVE_SHA256:-}" ]]; then ... fi`.
   - When `EVAL_REV == DEFAULT_EVAL`, the `elif` branch is skipped and `UPB_EVAL_NATIVE_SHA256` is **silently ignored**.
   - **Failure mode:** If a caller sets `UPB_EVAL_NATIVE_SHA256` for a newer evaluator but omits, empties, or mistypes `UPB_EVAL_NATIVE_REV` (so `EVAL_REF` defaults to `0e369e6`), the script passes the hardcoded `0e369e6` hash check and silently runs the historical evaluator instead of failing closed on the mismatched SHA-256.
   - **Fix:** Check `UPB_EVAL_NATIVE_SHA256` in an independent `if [[ -n "${UPB_EVAL_NATIVE_SHA256:-}" ]]` block (not `elif`), so any caller-supplied hash is enforced even when `EVAL_REV == DEFAULT_EVAL`.

2. **Blocking — Broken `.complete` sentinel and non-atomic in-place bundle rewrite (lines 26–31):**
   - Line 26 checks `if [[ ! -s "$B/.complete" ]]` (`-s` requires a file with size **> 0**), while line 30 creates a **0-byte** file via `touch "$B/.complete"`.
   - Because `$B/.complete` is always 0 bytes, the condition is **always true** on every execution:
     - Every run truncates and rewrites `$EVAL`, `$B/upbn/*.py`, and `$B/SHA256SUMS` in place, defeating the cache sentinel and creating a write/read race if two processes ever share `$UPB_RUNTIME` with the same `(EVAL_REV, REV)`.
     - Line 37 (`sha256sum -c --quiet SHA256SUMS`) is reduced to checking files freshly generated and hashed lines earlier in the same process rather than verifying a persisted bundle.
     - `$B/.complete` is also created *before* the expected SHA-256 check on lines 32–36, leaving a marked bundle on disk even when the SHA check fails.
   - **Fix:** Materialise into a temporary directory under `$UPB_RUNTIME/pinned/`, verify the expected evaluator SHA-256 *before* writing `SHA256SUMS` and non-empty `.complete`, and atomically rename into `$B` (testing `-s` only on a non-empty marker, or testing `-f`).

3. **Moderate — Unvalidated `UPB_EVAL_NATIVE_SHA256` format and `echo` usage (lines 22–24, 35):**
   - Line 22 only tests `-n "${UPB_EVAL_NATIVE_SHA256:-}"`, and line 35 pipes `echo "$UPB_EVAL_NATIVE_SHA256  $EVAL"` into `sha256sum -c --quiet`.
   - `echo` interprets leading `-n`/`-e`/`-E` flags, and malformed/whitespace-only values fail late (after materialising `$B` and running `upb_guard_budget`) with exit `1` instead of a clean early refusal with exit `4`.
   - **Fix:** Validate `[[ "$UPB_EVAL_NATIVE_SHA256" =~ ^[0-9a-fA-F]{64}$ ]]` up front (exit `4` on failure) and use `printf '%s  %s\n'`.

4. **Moderate — Non-recursive `upbn/` extraction and globbed hashing (lines 29–30, 41):**
   - Line 29 runs `git -C "$UPB_REPO" ls-tree --name-only "$REV" upbn/ | grep '\.py$'` without `-r`. Any subdirectory/subpackage under `upbn/` in a newer `UPB_EVAL_UPBN_REV` will be silently omitted from `$B`, `SHA256SUMS`, and `standalone_provenance.txt`.
   - Lines 30 and 41 glob `upbn/*.py` on disk rather than the exact extracted file list; combined with in-place reuse (Bug 2), any stray `.py` file in `$B/upbn/` would be hashed into `SHA256SUMS`.

---

### Area-by-Area Check (Measured Facts vs. Hypotheses)

- **Evaluator revision selection (lines 18–25):**
  - *Measured fact:* Uses `git rev-parse --verify "${REF}^{commit}"` for `UPB_EVAL_UPBN_REV` (default `16ceef2`), `UPB_EVAL_NATIVE_REV` (default `0e369e6`), and `DEFAULT_EVAL` (`0e369e6`), and isolates bundle directories by full resolved SHAs (`eval_${EVAL_REV}_upbn_$REV`). Materialising via `git show` prevents dirty working-tree edits in `scripts/eval_upb_native.py` or `upbn/` from leaking into `$B`.
  - *Measured fact:* `0e369e6` and `16ceef2` are 7-character prefixes (fail closed if ever ambiguous or absent in a shallow clone; full 40-char SHAs would remove ambiguity risk).
  - *Hypothesis / unverified:* Whether a newer `UPB_EVAL_NATIVE_REV` imports additional modules outside `scripts/eval_upb_native.py` and top-level `upbn/*.py`, and whether `env.sh` sets `PYTHONPATH` in a way that could silently resolve missing imports from the unpinned `$UPB_REPO` checkout.

- **SHA checks (lines 22–24, 30, 32–37):**
  - *Measured fact:* Non-default `EVAL_REV` refuses without `UPB_EVAL_NATIVE_SHA256` (exit `4`). Default `EVAL_REV` checks hardcoded `e110835478202977f46a3df0de145ed0c021c6de0fe2dcd6cd17cccdbb4ed52f`. However, Bug 1 skips `UPB_EVAL_NATIVE_SHA256` when `EVAL_REV == DEFAULT_EVAL`, Bug 2 defeats persisted `SHA256SUMS` integrity, and SHA mismatch exits `1` (from `sha256sum`) rather than `4`.
  - *Measured fact:* `UPB_EVAL_UPBN_REV` has no external SHA check in this wrapper; the comment (lines 16–17) delegates encoder-source matching to the evaluator's own contract check.
  - *Hypothesis / unverified:* Whether `eval_upb_native.py` at both `0e369e6` and the intended newer R0 revision actually enforces the encoder-source contract check without bypass, and whether the queue runner distinguishes exit code `4` (contract/budget refusal) from exit code `1`.

- **Interaction with standalone budget/contract (lines 8–12, 38–40):**
  - *Measured fact:* `test -s "$CKPT"`, `test -s "$PAN"`, `test ! -e "$OUT/results.json"`, and `upb_guard_budget "$(dirname "$OUT")/guards_$(basename "$OUT")" || exit 4` all execute before the GPU invocation on line 38.
  - *Measured fact:* `mkdir -p "$(dirname "$OUT")"` and `upb_guard_budget` run *before* ref resolution, SHA-presence refusal, and SHA verification (lines 18–37), so a misconfigured invocation can leave directory/guard side effects before failing.
  - *Hypothesis / unverified:* Exact behavior of `env.sh`, `guards.sh` (`upb_guard_budget`, whether it includes ledger gating or writes non-idempotent guard files), and how `eval_upb_native.py` handles repeated flags when `"$@"` overrides hardcoded defaults such as `--languages kab` or `--seed 11` (line 40).

- **Reproducibility record (line 41):**
  - *Measured fact:* `$OUT/standalone_provenance.txt` records `commit $(upb_commit)`, `evaluator_rev $EVAL_REV (from $EVAL_REF)`, `upbn_rev $REV (from $REV_REF)`, and `sha256sum` of `$EVAL`, `$B/upbn/*.py`, `$PAN`, and `$CKPT`. It is written only after `$EVAL` succeeds.
  - *Measured fact (gap):* `standalone_provenance.txt` does **not** record `CFG`, the forwarded `"$@"` evaluator arguments, `UPB_EVAL_NATIVE_SHA256`, or `$OUT/results.json` itself.
  - *Hypothesis / unverified:* Whether `upb_commit` (from `env.sh`) flags a dirty working tree (relevant because `run_generate.sh` itself runs from the checkout) and whether `eval_upb_native.py` records all effective CLI flags in `$OUT/results.json`.

- **Default path preservation of historical pinned behavior:**
  - *Measured fact:* With `UPB_EVAL_NATIVE_REV`, `UPB_EVAL_NATIVE_SHA256`, and `UPB_EVAL_UPBN_REV` unset, the script selects `EVAL_REF=0e369e6` (verified against `e110835478202977f46a3df0de145ed0c021c6de0fe2dcd6cd17cccdbb4ed52f`) and `REV_REF=16ceef2`, runs `upb_guard_budget` first, and passes the fixed `--seed 11 --cfg "$CFG" --lang-mode true --unknown-language null --min-seconds 0 --max-seconds 30 --languages kab --per-language 100000 "$@"` arguments.
  - *Unverified (not in supplied input):* Because the pre-change `run_generate.sh` was not inlined, byte-for-byte comparison against the prior bundle path, CLI defaults, and `standalone_provenance.txt` schema cannot be verified from this single file alone.

### Summary of What Was Not Verified
- `standalone/env.sh`, `standalone/guards.sh`, the pre-change `standalone/run_generate.sh`, the queue runner's exit-code handling, and `scripts/eval_upb_native.py` (at `0e369e6` or the target R0 revision) were not supplied and were not inspected.
- No commands or tests were executed.

HOLD
