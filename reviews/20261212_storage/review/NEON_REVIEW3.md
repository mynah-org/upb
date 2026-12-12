### (A) Round-2 Findings (#1–#10)

1. **#1 (crash stub becomes `last`) — NOT CLOSED** (**BLOCKER**)
   - **Location:** [family_manifest.py](file:///Users/gabrielemastrapasqua/source/personal/upb/tools/storage/family_manifest.py) (`decide`).
   - **Scenario:** `floor = 0.5 * sizes[len(sizes) // 2]` fails in two realistic ways:
     1. An ENOSPC/SIGKILL crash partway through saving `checkpoint_00003000.pt` leaves a 60%–99% truncated file (e.g., 600 MB vs. two 1 GB checkpoints → `floor = 500 MB`). The corrupt file passes `>= floor`, becomes `last` and `newest`, and marks the last good checkpoint (`checkpoint_00002000.pt`) `REMOVE: intermediate` (and `optim_00002000.pt` `REMOVE: optimizer_intermediate`).
     2. A short run with 1 good checkpoint (500 MB) and 2 tiny crash stubs (0 B, 4 KB) has `sizes = [0, 4096, 500M]`, `floor = 2048`. The 4 KB stub becomes `last`, marking the only valid 500 MB checkpoint `REMOVE: intermediate`.

2. **#2 (live match missed run dir without trailing slash and 2-component names) — NOT CLOSED** (**MAJOR**)
   - **Location:** [lifecycle.py](file:///Users/gabrielemastrapasqua/source/personal/upb/tools/storage/lifecycle.py) (`_tail`, `named_live`).
   - **Scenario:** Trailing-slash omission is fixed, but `run = _tail(parts[:-1])` reuses a file-path helper that tests `parts[-2] in _GENERIC`. For the repo's `.../runs/<name>/checkpoint_*.pt` layout (e.g., `runs/W2-*`, `runs/PARENT/*` in [storage_policy.json](file:///Users/gabrielemastrapasqua/source/personal/upb/config/storage_policy.json)), `parts[:-1][-2]` is `"runs"` (generic), forcing 3 components (`<parent>/runs/<name>`). A live queue entry naming `$STAGE/runs/<name>`, `runs/<name>`, or `~/link/runs/<name>` is missed by both `named_live` and `tree_in_use`.

3. **#3 (every file in run dir and every `"saved"` line dropped) — NOT CLOSED** (**BLOCKER**)
   - **Location:** [family_manifest.py](file:///Users/gabrielemastrapasqua/source/personal/upb/tools/storage/family_manifest.py) (`OWN_FILES`, `own_record`).
   - **Scenario:** `OWN_LINE` is fixed, but `OWN_FILES` drops `best.json` and `results.json` directly in `run_dir`, and `own_record` still drops **all** files in `run_dir/logs/` unconditionally. If a historical run trained past its best step and recorded the winner in `run_dir/best.json` (without a separate `best_checkpoint.pt`), or an evaluator wrote `run_dir/results.json` or `run_dir/logs/eval_7000.log` citing an intermediate checkpoint, that reference is dropped and the checkpoint becomes `REMOVE: intermediate`.

4. **#4 (count + bytes do not identify a set) — CLOSED.** `would_remove_set_sha256` pins sorted `(path, dev, ino, bytes)` and `--execute` enforces an exact match.

5. **#5 (active campaign tree prunable through policy gap) — NOT CLOSED** (**BLOCKER**)
   - **Location:** [lifecycle.py](file:///Users/gabrielemastrapasqua/source/personal/upb/tools/storage/lifecycle.py) (`tree_in_use`, CLI `prune-manifest`), [storage_policy.json](file:///Users/gabrielemastrapasqua/source/personal/upb/config/storage_policy.json).
   - **Scenario:**
     1. `tree_in_use` only checks literal `r + "/"`, `realpath(r) + "/"`, and `"~" + ... + "/"`. It returns `False` when live queue entries use `$STAGE/...` (the project's convention, even in `test_prune_manifest.py`), `$HOME/...`, relative paths, or name the tree root without a trailing slash (`"cwd": "/home/u/.../upb_native_r9"`, `"cd ~/.../upb_native_r9 && ..."`).
     2. In [storage_policy.json](file:///Users/gabrielemastrapasqua/source/personal/upb/config/storage_policy.json), `HISTORICAL` includes `~/fable-upb-staging/regression/*`, which is a superset of `RECENT` `~/fable-upb-staging/regression/upb_native_r9/*`, while `protected` only guards `W2-*` inside `upb_native_r9` and `prune-manifest` ignores `rules`/`RECENT`. Generating a manifest for `--family regression=~/fable-upb-staging/regression` walks into `upb_native_r9`; whenever its queue uses `$STAGE`/`$HOME` or is briefly all-`PASS` between batches, active non-`W2-*` runs become prunable.

6. **#6 (optimizer of restarted run's newest checkpoint read as intermediate) — CLOSED.** `int(o.group(1)) in (last, newest_step)` classifies `optim_<newest>.pt` as `optimizer_last`.

7. **#7 (text records reached through a symlink not read) — NOT CLOSED** (**MAJOR**)
   - **Location:** [family_manifest.py](file:///Users/gabrielemastrapasqua/source/personal/upb/tools/storage/family_manifest.py) (`references`).
   - **Scenario:** Symlinked *files* with a `TEXT_EXT` name are now read, but symlinked *directories* under `--refs` are still stripped (`dirs[:] = [... and not os.path.islink(...)]`) and are not reported in `records_too_large_or_unreadable`. Any evaluation/report directory reached via a symlink under `--refs` (e.g., `~/workspace/eval_reports -> ...`) is silently omitted, making checkpoints cited only there `REMOVE: intermediate`.

8. **#8 (live statuses as allow-list) — CLOSED.** `e.get("status") != "PASS"` fails closed on unknown, missing, `FAILED`, and `BLOCKED` statuses.

9. **#9 (listing names over-matched; paths not printed) — NOT CLOSED** (**MAJOR**)
   - **Location:** [family_manifest.py](file:///Users/gabrielemastrapasqua/source/personal/upb/tools/storage/family_manifest.py) (`INVENTORY_NAME`, `main`).
   - **Scenario:** `INVENTORY_NAME` matches generic basenames anywhere under `--refs` — `weights.*`, `refs.*`, `groups.*`, `group_*.*`, `classified.*` (`.json`/`.jsonl`/`.tsv`/`.txt`). A real file such as `refs.json`, `weights.json`, or `group_afr.tsv` anywhere in `--refs` is skipped as a storage listing, and terminal output truncates after 40 paths (`notes["inventories"][:40]`).

10. **#10 (journal error after unlink misreported; pre-pass re-read per file) — NOT CLOSED** (**MAJOR**)
    - **Location:** [lifecycle.py](file:///Users/gabrielemastrapasqua/source/personal/upb/tools/storage/lifecycle.py) (`prune_manifest`).
    - **Scenario:**
      1. When `log()` fails with `OSError` (e.g., ENOSPC/EIO after an unlink), the `except OSError` sets `report["journal_failed"]` and runs `break` — landing immediately on the unguarded `log({"event": "end", ...})` (and `jf.close()` on `with` exit). That raises an uncaught `OSError`, crashing `prune-manifest` before returning `report` so `OUT.json` is never written and the summary of what was removed is lost.
      2. If `log({"event": "removing", ...})` fails on ENOSPC while the shorter `log({"event": "error", ...})` succeeds, the loop does not `break` and keeps attempting subsequent files.
      3. In the pre-pass, `check(..., live0, busy0) if live0 is not None and busy0 is not None else check(...)` conflates "not passed" with "failed to read": when `live0` or `busy0` is `None`, it re-reads queues and `/proc` on every file in `plan` (and if a transient queue error clears mid-pre-pass, half the plan is skipped and half becomes eligible).

---

### (B) New Defects Introduced by Round-2 Corrections

All concrete new defects introduced by the round-2 patches are already detailed in (A):
1. **BLOCKER** — Stub rule (`0.5 * median` over all checkpoints including stubs): [family_manifest.py](file:///Users/gabrielemastrapasqua/source/personal/upb/tools/storage/family_manifest.py) `decide()` (see #1).
2. **BLOCKER** — `OWN_FILES` (`best.json`, `results.json`) + unconditional `run_dir/logs/` exclusion: [family_manifest.py](file:///Users/gabrielemastrapasqua/source/personal/upb/tools/storage/family_manifest.py) `OWN_FILES`, `own_record()` (see #3).
3. **BLOCKER** — `tree_in_use` requiring full absolute/`~` root plus trailing `/`: [lifecycle.py](file:///Users/gabrielemastrapasqua/source/personal/upb/tools/storage/lifecycle.py) `tree_in_use()` (see #5).
4. **MAJOR** — `_tail(parts[:-1])` misclassifying `.../runs/<name>` as needing 3 components: [lifecycle.py](file:///Users/gabrielemastrapasqua/source/personal/upb/tools/storage/lifecycle.py) `_tail()`, `named_live()` (see #2). The boundary regex itself is sound.
5. **MAJOR** — Journal-failure `break` hitting unguarded `log({"event": "end", ...})`, plus pre-pass `None` sentinel re-reads: [lifecycle.py](file:///Users/gabrielemastrapasqua/source/personal/upb/tools/storage/lifecycle.py) `prune_manifest()` (see #10). The tombstone ordering itself (`removing`+`fsync` → `unlink` → record → `removed`+`fsync`) is sound.

Checked with **no new safety defect found**: `OWN_LINE`, `would_remove_set_sha256` (combined with `manifest_sha256` and `mtime_ns` checks), and `'not PASS = live'` (only a fail-safe operational effect: old `FAILED`/non-`PASS` entries in passed queue files will conservatively block a tree in the dry run).

---

### (C) Verdict, Required Changes, and Residual Risk

**Verdict: NO-GO** for a first `--execute` on `intermediate` and `optimizer_intermediate` (HISTORICAL families). While the core execution safety (pre/post-hash rechecks, `dir_fd` unlink, `set_sha256`, hardlink/symlink guards) is strong, #1, #3, and #5 can still delete a historical run's last valid checkpoint, a best/evaluated intermediate checkpoint, or an active `upb_native_r9` run inside `regression/`.

**Exactly what must change before the first `--execute`:**
1. **Stub rule ([family_manifest.py](file:///Users/gabrielemastrapasqua/source/personal/upb/tools/storage/family_manifest.py)):** Compute `floor` from `max(f["bytes"] for f in cks)` (e.g., `0.9 * max_size`) rather than `0.5 * median` so truncated 51%–99% checkpoints and multi-stub runs fail safe as `KEEP: unknown` and never become `last`. Add tests for a 60% partial-write stub and a 1-good + 2-tiny-stub run.
2. **Own-record filter ([family_manifest.py](file:///Users/gabrielemastrapasqua/source/personal/upb/tools/storage/family_manifest.py)):** Remove `best.json` and `results.json` from `OWN_FILES`; inside `run_dir/logs/`, exclude only trainer logs matching `train[A-Za-z0-9_.\-]*\.log` (not arbitrary eval logs or JSON files). Add tests.
3. **Policy + `tree_in_use` + `named_live` ([storage_policy.json](file:///Users/gabrielemastrapasqua/source/personal/upb/config/storage_policy.json), [lifecycle.py](file:///Users/gabrielemastrapasqua/source/personal/upb/tools/storage/lifecycle.py)):** Add `~/fable-upb-staging/regression/upb_native_r9/*` (and `~/fable-upb-staging/gap_cycle_*` while active) to `protected` — or enforce `RECENT` exclusions in `prune-manifest` — so pruning `regression` cannot touch `upb_native_r9`. In `tree_in_use`, match without a required trailing slash (boundary regex) and also match the tree's 2-component tail (so `$STAGE/...`, `$HOME/...`, and `cwd` match). In `named_live`, check `parts[-1] in _GENERIC` (not `parts[-2]`) when computing the run-directory tail so `.../runs/<name>` matches 2-component `runs/<name>`. Add tests for `$STAGE`, `$HOME`, trailing-slash-free `cwd`, and `runs/<name>`.
4. **Journal failure & pre-pass sentinel ([lifecycle.py](file:///Users/gabrielemastrapasqua/source/personal/upb/tools/storage/lifecycle.py)):** On any `OSError` from `log()`, set `report["journal_failed"]` and stop immediately; skip `log({"event": "end", ...})` when `journal_failed` is set, and guard the end-log/close so `report` is always returned and `OUT.json` is written. Use a distinct `_UNSET` sentinel in `check()` instead of `None` so failed `live0`/`busy0` are not re-read per file in the pre-pass. Add a journal-failure test.
5. **Inventory exclusions & symlinked record dirs ([family_manifest.py](file:///Users/gabrielemastrapasqua/source/personal/upb/tools/storage/family_manifest.py)):** Remove the generic basenames `weights`, `refs`, `groups`, `group_*`, `classified` from `INVENTORY_NAME` (or restrict exclusions to an explicit audit path/schema) and print all skipped listings (or a clear truncation warning). Either walk symlinked directories under `--refs` with a visited `(dev, ino)` cycle guard, or record and print skipped symlinked directories in `notes` so omissions are visible.

**Residual risk for the owner (after the fixes above):**
Dependencies recorded only on the other machine, in unsearched file formats, or by run-and-step shorthand without a path (e.g., `s4@7000`) remain invisible to the manifest and rely on the milestone file and your review against each family's training record. Unlinking does not coordinate with the queue runner's lock, so a job queued in the brief window between the post-hash check and `unlink` could race unless the queue runner is idle for the pruned tree; likewise, `open_files()` checks `/proc/<pid>/fd` only and would not see a file that a process memory-mapped and closed its descriptor on. A checkpoint whose run continued past an undocumented, unreferenced intermediate step with no `best.json`/eval record naming it will be offered as `intermediate` and can only be caught during dry-run review. Because deletion is irreversible and only hashes (not weights) are saved in the journal, any misclassified `intermediate` cannot be recovered once removed.

**Not verified in this review:** Static review of the provided code and tests only; `pytest` was not executed and the live DGX filesystems, symlink layouts, and queue files were not inspected.
