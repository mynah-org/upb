### (A) First-round blockers — closure status

**Closed** (do not repeat):
- Prefixed weight names (`best_checkpoint_*`, `ema_*`, `optim_extra_*`) kept via `.fullmatch` (N1/L4, partial — see #1, #6 below).
- 60-mention threshold removed and 64 MB ceiling with unreadable files reported (N4/L3 — minor caveat in #9).
- Unmatched milestones recorded and counted (N6 — minor UX note in #9).
- Accepted scope limits stated (N7).
- Protected-glob `~` expansion with real/written home and root refusal (N9 — policy gap in #5).
- Post-hash re-check, per-FD `open_files()` error handling, `dir_fd` unlink, nanosecond timestamps, exact anchor name (N12–N14/L7, L8, L10 — aside from #1).
- Dry-run approval numbers taken from `prune-manifest` itself (N15/L12).

**Not verified in this round:**
- **`make_snapshot.py` (N17–N20 / L13, L14):** not included in the review bundle; remains unverified.
- **`LIVE_STATES` definition in `lifecycle.py`:** not included in the excerpt; exact member list unverified (see #8).
- **Tests were not executed here** (static review of the provided bundle only).

**Not closed (carried into numbered findings below):**
- **N1/L4 (partial):** small/corrupt last checkpoint demotes the last healthy checkpoint (#1); restarted run's newest optimizer is misclassified as `optimizer_intermediate` (#6).
- **N2/L5 (partial):** symlinked text records under `--refs` are skipped without reading (#7).
- **N3/L1:** `OWN_LINE` still drops real references in evaluation and child `.log`/`.out` files (#3).
- **N5/L2:** `own_record` still drops evaluation/selection files stored directly inside `run_dir/` (#3).
- **N10/L9:** `named_live` fails on run directories without a trailing slash and on 2-component `${VAR}/<run>/checkpoint_*.pt` paths (#2); `live_text` uses a status allowlist (#8).
- **N14/L6:** binding only to `expected_files` + `expected_bytes` still allows deleting a different set of files (#4).
- **N11/L11 (edge case):** journal `OSError` after `os.unlink` misreports an already-deleted file as `skipped` and can crash without writing `OUT.json` (#10).

---

### (B) Numbered findings (unclosed blockers & new defects)

1. **[BLOCKER] A 0-byte or truncated highest-step crash checkpoint becomes both `last` and `newest`, deleting the last valid checkpoint**
   - **Location:** `tools/storage/family_manifest.py` (`weights_under`, `decide`); `tools/storage/lifecycle.py` (`prune_manifest` anchor construction).
   - **Defect (new, introduced by removing `min_bytes` for `CKPT`):** Any `checkpoint_<step>.pt` is now kept in `cks` regardless of size. If a run crashed (OOM/preemption/disk-full) mid-save and left a 0-byte or partial `checkpoint_00003000.pt`, it has both the highest step and the newest `mtime_ns`.
   - **Concrete scenario:** Run `r` has healthy 500 MiB `checkpoint_00002000.pt` and a 0-byte crash stub `checkpoint_00003000.pt`. `decide()` sets `last = 3000` and `newest = checkpoint_00003000.pt`, marking `checkpoint_00002000.pt` as `REMOVE: intermediate`. `prune_manifest` uses the 0-byte stub as the run's anchor, passes all checks, and deletes `checkpoint_00002000.pt`, destroying the run's only valid weights.
   - **Fix:** Exclude empty/anomalously small checkpoints (e.g., `st_size == 0` or significantly smaller than peers in the same run) from satisfying `last`/`newest`/anchor on their own, or keep the highest-step full-sized checkpoint alongside any anomalous file.

2. **[BLOCKER] `named_live()` misses live queue entries naming a run directory without a trailing slash, and misses 2-component `${VAR}/<run>/<file>` mentions**
   - **Location:** `tools/storage/lifecycle.py` (`named_live`); masked by `tests/test_prune_manifest.py` (`live_run_dir` case).
   - **Defect (new):**
     1. Run-directory matching builds `"/".join(parts[-3:-1]) + "/"` (requiring a trailing `/`). Real CLI flags and JSON fields (`--run-dir $STAGE/fam/a/run`, `"run_dir": "/home/u/fam/a/run"`) almost never carry a trailing slash. The test only passed because it wrote `$STAGE/fam/a/run/`.
     2. File matching uses `parts[-3:]` unconditionally. For runs without a `run/` subdirectory (`/home/u/fam/s4/checkpoint_00000500.pt`), `parts[-3:]` is `fam/s4/checkpoint_00000500.pt` and `parts[-3:-1] + "/"` is `fam/s4/`. A live entry using `$FAM/s4/checkpoint_00000500.pt` matches none of the forms in `forms`.
   - **Concrete scenario:** A job queued after manifest generation has `{"status": "PENDING", "command": "python eval.py --run-dir $STAGE/fam/a/run --step 500"}` (no trailing slash) or `{"status": "PENDING", "command": "eval $FAM/s4/checkpoint_00000500.pt"}`. `named_live()` returns `False`, and `prune_manifest --execute` deletes the checkpoint needed by the pending job.
   - **Fix:** Match the run directory with a boundary check (followed by `/`, `"`, `'`, whitespace, `,`, `}`, or EOL) rather than requiring `/`, and mirror `family_manifest.tail_key()` (2 components when parent is not in `GENERIC`, 3 otherwise) for both the file and its run directory.

3. **[BLOCKER] `own_record()` and `OWN_LINE` drop real evaluation and child-resume references**
   - **Location:** `tools/storage/family_manifest.py` (`own_record`, `OWN_LINE`, `references`).
   - **Defect:**
     1. `own_record(record, run_dir)` discards **every** file directly in `run_dir/` or `run_dir/logs/` (not just the run's own progress/training logs as claimed in the dispositions).
     2. `OWN_LINE` (`\bsaved\b|\bnew best\b|no optimizer state for`) is applied to **every** `.log`/`.out` file under `--refs`, including evaluation logs, SLURM `.out` files, and child training logs.
   - **Concrete scenarios:**
     - An evaluation script writes `eval_raw_ema_7000.json` or `metrics.json` directly into `fam/s4/run/` referencing `checkpoint_00007000.pt` -> dropped by `own_record` -> checkpoint marked `REMOVE: intermediate`.
     - An evaluation log `eval_s4.log` logs `evaluated .../s4/run/checkpoint_00007000.pt; saved report to .../out.json`, or a child log `child.log` logs `loaded .../s4/run/checkpoint_00007000.pt (no optimizer state for parent)` -> line dropped by `OWN_LINE` -> checkpoint marked `REMOVE: intermediate`.
   - **Fix:** Restrict `own_record` to known trainer-progress filenames (or exclude eval/metrics/report/config files), and apply `OWN_LINE` only to lines matching the trainer's actual save message (and only for the run's own training log, not arbitrary `.log`/`.out` files).

4. **[BLOCKER] Authorisation bound only to `(expected_files, expected_bytes)` allows deleting a different set of files**
   - **Location:** `tools/storage/lifecycle.py` (`prune_manifest`).
   - **Defect (new / unclosed N14/L6):** Checkpoints from the same model architecture have identical byte and block-allocated sizes. If file A is skipped during dry run and becomes eligible before `--execute` while equal-sized file B becomes skipped, `would_files` and `would_bytes` still match `expected_files` and `expected_bytes`.
   - **Concrete scenario:** Both `run1/checkpoint_00001000.pt` and `run2/checkpoint_00001000.pt` are `REMOVE: intermediate` with identical `allocated` bytes `B`. At dry run, `run1` has a `RUNNING` queue entry (skipped), so `would_remove` lists only `run2` (`expected_files=1, expected_bytes=B`), which the owner approves. Before `--execute`, `run1` finishes (`PASS`) and `run2` gets a `PENDING` job. At `--execute`, `eligible` is `[run1]`, matching `(1, B)`, and `run1` is deleted despite never appearing in the approved dry-run list.
   - **Fix:** Compute and return `expected_set_sha256` (SHA-256 of the sorted `(path, dev, ino, bytes)` tuples of `eligible`) in the dry-run report, require it in `auth`, and verify exact equality before `--execute`.

5. **[BLOCKER] `storage_policy.json` nests the current campaign (`upb_native_r9`) inside `HISTORICAL`'s `regression/*`, and `prune-manifest` ignores `rules`**
   - **Location:** `config/storage_policy.json` (`protected` vs `rules`); `tools/storage/lifecycle.py` (CLI `prune-manifest`).
   - **Defect:** `HISTORICAL` includes `~/fable-upb-staging/regression/*`, which is a superset of `RECENT`'s `~/fable-upb-staging/regression/upb_native_r9/*`. `prune-manifest` passes only `policy["protected"]` to `prune_manifest()` (which protects only `W2-*` and `FROM-PEER/W2-*` under `upb_native_r9`, not the rest of `upb_native_r9` or `gap_cycle_*`).
   - **Concrete scenario:** Running `family_manifest.py` with `--family regression=~/fable-upb-staging/regression` sweeps active non-`W2-*` R9 runs into the "historical" family; `protected_match()` allows `prune-manifest --execute` to delete their intermediates/optimizers.
   - **Fix:** Add `~/fable-upb-staging/regression/upb_native_r9/*` and `~/fable-upb-staging/gap_cycle_*` to `protected` for historical cleanup runs (or enforce policy class exclusions directly in `family_manifest.py` / `lifecycle.py`).

6. **[MAJOR] Restarted shorter run's newest optimizer is misclassified as `optimizer_intermediate`**
   - **Location:** `tools/storage/family_manifest.py` (`decide`).
   - **Defect (new):** `decide()` keeps the newest checkpoint (`KEEP: newest`) when a restarted run has a lower step than an older run in the same directory, but `optim_<step>.pt` is classified as `optimizer_last` **only** when `int(o.group(1)) == last` (highest step), ignoring the `newest` checkpoint's step.
   - **Concrete scenario:** Old run reached step 5000 (`checkpoint_00005000.pt`, `optim_00005000.pt`); restarted run reached step 2000 (`checkpoint_00002000.pt`, `optim_00002000.pt`, newer `mtime_ns`). Authorizing only `intermediate` + `optimizer_intermediate` (intending to preserve resumability) deletes `optim_00002000.pt`.
   - **Fix:** Classify `optim_<step>.pt` matching either `last` or `newest`'s step as `optimizer_last`.

7. **[MAJOR] Symlinked text files (and symlinked record directories) under `--refs` are never read for references**
   - **Location:** `tools/storage/family_manifest.py` (`references`).
   - **Defect (new):** `if os.path.islink(p): targets.add(os.path.realpath(p)); continue` skips reading any symlinked `.json`/`.yaml`/`.sh`/`.log` record under `--refs` (e.g., `active_queue.json -> ...`, `latest_eval.json -> ...`). Its contents are never searched for checkpoint citations.
   - **Concrete scenario:** A symlink `records/current_eval.json -> /other/dir/eval_7000.json` cites `fam/s4/run/checkpoint_00007000.pt`. `references()` adds `eval_7000.json` to `link_targets` (irrelevant for weights) and skips scanning it, leaving `checkpoint_00007000.pt` unreferenced (`REMOVE: intermediate`).
   - **Fix:** Record the link target AND still scan symlinked text files (tracking realpaths visited to avoid cycles/duplicates).

8. **[MAJOR] `live_text()` filters queue entries by an allowlist (`LIVE_STATES`) instead of failing closed on unknown statuses**
   - **Location:** `tools/storage/lifecycle.py` (`live_text`).
   - **Defect:** `if e.get("status") in LIVE_STATES` silently treats any entry with a missing, lowercase, typoed, or newly added non-terminal status (e.g., `QUEUED`, `PAUSED`, `RETRY`, `pending`) as final/inactive. (Note: `LIVE_STATES` itself was not in the review excerpt.)
   - **Concrete scenario:** A queue entry with `"status": "QUEUED"` or `"status": "pending"` referencing `checkpoint_00000500.pt` is omitted from `live`, allowing deletion.
   - **Fix:** Explicitly enumerate terminal statuses (`FINAL_STATES`) and treat anything not in `FINAL_STATES` as live (or fail closed when an unknown status appears).

9. **[MINOR] `INVENTORY_NAME` over-matches common artifact filenames; stdout omits skipped inventory paths and unmatched milestone paths**
   - **Location:** `tools/storage/family_manifest.py` (`INVENTORY_NAME`, `main`).
   - **Defect:** Unanchored substrings `weights\.json`, `classified\.json`, `groups\.json`, `inventory`, and `r9_manifest` will exclude legitimate research/eval files (e.g., `eval_weights.json`, `classified.json`, `model_inventory.md`) from reference scanning, and `main()` prints only the counts of `inventories` and `milestones_without_a_file` (not their paths).
   - **Fix:** Anchor/restrict inventory exclusions (e.g., require storage-audit path/prefix) and print unmatched milestone paths and skipped inventory paths (or cap at N with explicit notice).

10. **[MINOR] Journal error handling after `os.unlink` and pre-pass `/proc` + queue churn**
    - **Location:** `tools/storage/lifecycle.py` (`prune_manifest`).
    - **Defect:**
      1. `log({"event": "removed", "path": p})` is inside `try:` after `os.unlink()`. If `fsync` raises `OSError` (e.g., `ENOSPC` on a nearly full disk), the `except OSError:` handler records the already-unlinked file in `skipped` (not `removed`) and calls `log({"event": "error", ...})` again, likely crashing without writing `OUT.json`. (The pre-unlink `removing` WAL entry is still preserved on disk.)
      2. The pre-pass calls `check()` — re-parsing all queue files and scanning all `/proc/*/fd` — once per candidate file (thousands of times before any hashing starts).
    - **Fix:** Keep `report["removed"].append(...)` immediately after `os.unlink`, handle post-unlink journal write errors cleanly (abort cleanly rather than misclassifying as `skipped`), and hoist `live_text()` + `open_files()` once for the pre-pass (while keeping per-file re-reads inside the execute loop).

*(Note on the `dir_fd` unlink block: `O_DIRECTORY | O_NOFOLLOW` + `fstat(dfd)` vs `stat(dirname)` + `stat(basename, dir_fd=dfd)` vs `before` + `realpath == normpath` + pre-unlink `fsync` is sound and closes the symlink/mount-swap race up to the irreducible POSIX kernel window.)*

---

### (C) Go / No-Go verdict and owner risk summary

- **Historical families (`intermediate` and `optimizer_intermediate`):** **NO-GO** on the current code. While the core `dir_fd` unlink, WAL tombstone journaling, and post-hash re-checks are strong, findings **#1** (0-byte/truncated crash checkpoint deleting the last valid checkpoint), **#2** (`named_live` trailing-slash & 2-component misses), **#3** (`own_record` / `OWN_LINE` dropping eval JSONs in `run_dir/` and eval/child logs), **#4** (equal-size set swap under count+bytes approval), and **#5** (`regression/*` sweeping in `upb_native_r9`) are all concrete, realistic data-loss bugs with small, straightforward fixes. Fix #1–#8, add targeted regression tests for each, verify `make_snapshot.py` if it is in scope, and then a first `--execute` on historical families (explicitly excluding `upb_native_r9` and `gap_cycle_*`) is viable.
- **Current campaign tree (`upb_native_r9`, `gap_cycle_*`):** **HARD NO-GO**, even for `intermediate` and `optimizer_intermediate`. On an active tree, #1 (in-flight/crashed checkpoint stubs), #2 (live run-dir matching without trailing slash), #5 (policy protection gap), #6 (restarted run's newest optimizer deleted), and #8 (status allowlist), plus the uncoordinated window with the worker's queue lock, create unacceptable risk of breaking active or resumable experiments.

**Residual risks to tell the owner (even after #1–#8 are fixed):**
Reference discovery only inspects text files up to 64 MB of known extensions on the same machine, so any checkpoint needed only by a record on the other machine, inside an unsearched format (e.g., binary/SQLite/compressed archive), or cited solely as `run@step` without a path is invisible unless explicitly listed in the milestones file or caught during dry-run review. Because `prune-manifest` does not share a lock with the queue runner, a job submitted in the narrow window between the post-hash queue check / journal `fsync` and `os.unlink` (or a process holding an `mmap` after closing its file descriptor) can still race with deletion; the safest operational mitigation is to run `--execute` only when the queue runner is paused or idle, and never against an active campaign tree. Finally, `make_snapshot.py` was not included in this second-round review and remains unverified here.
