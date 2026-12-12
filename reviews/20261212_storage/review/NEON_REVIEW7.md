### (0) Previous-round MAJOR findings

1. **Stale retention picture (record, link, or milestone written after dry run) — CLOSED.**
   - Before touching the journal or any file, `prune_manifest` calls `decisions_now(body, sorted(fams))` (`lifecycle.py`), which invokes `family_manifest.current_decisions` to recompute every decision from the manifest's `families`, `reference_roots`, `min_mb`, and `milestones` unioned with the live `milestones_file` on disk. Any file in `eligible` whose current `(decision, reason)` is no longer `("REMOVE", f["reason"])` aborts the entire execution via `SystemExit`.
   - Verified by `test_a_dependency_that_appears_after_the_dry_run_refuses_the_whole_execution` (`record`, `symlink`, `milestone`, `hardlink_elsewhere`) and the `same_size_rewrite`/`other_size` cases in `test_every_stop_condition_stops_the_removal`.

2. **File replaced under the same name between last check and unlink — CLOSED.**
   - Inside `with _QueueLocks(queue_files):` and a held `O_DIRECTORY | O_NOFOLLOW` directory fd (`dfd`), after verifying `fstat(dfd)` and `realpath(p) == normpath(p)` and syncing the `"removing"` tombstone, the file is atomically renamed via `os.rename(base, private, src_dir_fd=dfd, dst_dir_fd=dfd)`. `os.stat(private, dir_fd=dfd, follow_symlinks=False)` compares `(st_dev, st_ino, st_size, st_mtime_ns, st_nlink)` against the hashed `before` tuple; any mismatch renames `private` back to `base` and skips the file; only an exact match is unlinked (`os.unlink(private, dir_fd=dfd)`) followed by `os.fsync(dfd)`.
   - Verified by `test_a_file_put_under_the_name_at_the_last_instant_is_restored_not_removed` and `test_the_queue_locks_are_held_for_each_removal_and_a_busy_lock_skips_the_file`.

---

### (A) Safety invariants at removal time

| Safety invariant | Enforced in code? | Enforced in tests? |
|---|---|---|
| **Authorisation binding & freshness**: exact manifest sha256, `mode == "delete"`, non-empty authoriser, valid families/reasons (`GROUP_REASONS` only), matching host, non-root, age `0 <= age_h <= 24h`, exact dry-run `(files, bytes, set_sha256)`, non-empty policy & queues, mandatory journal. | **Yes** (`prune_manifest` preamble). | **Yes** (`test_authorisations_that_do_not_fit_are_refused_before_anything_is_touched`, `test_a_different_set_of_the_same_count_and_size_is_not_the_approved_set`). |
| **Fresh retention picture**: decisions recomputed from live records, symlinks, hardlinks, stubs, and `milestones_file` before any removal; any regression refuses the whole run. | **Yes** (`decisions_now` / `current_decisions`). | **Yes** (`test_a_dependency_that_appears_after_the_dry_run_refuses_the_whole_execution`). |
| **Kept classes never eligible**: milestones, symlink targets (files or dirs), hardlinked files (`nlink > 1`), non-own references, runs with any stub (<90% of largest checkpoint or 0 B), `last`, `newest`, `best`, `export`, and `unknown` are always `KEEP`. | **Yes** (`family_manifest.decide` + `prune_manifest` filter). | **Yes** (`test_family_manifest.py` + `test_kept_files_are_never_removed_whatever_the_authorisation_says`). |
| **Policy & boundary protection**: path under family root, no symlink in path, non-matching `storage_policy.json` protected globs (written and resolved `~`), covering active campaign trees (`upb_native_r9`, `gap_cycle_*`) and archives. | **Yes** (`check`, `protected_match`, `storage_policy.json`). | **Yes** (`protected`, `protected_home`, `symlink_instead`, `symlinked_parent`). |
| **Queue & active-tree exclusion under lock**: queues fail closed unless readable lists of dicts; any non-`PASS` entry naming the tree, run dir, or file stops removal; re-checked before and after hashing under `<queue>.lock` exclusive `flock` held through unlink. | **Yes** (`live_text`, `tree_in_use`, `named_live`, `_QueueLocks`). | **Mostly**: busy-lock skip and all live-matching patterns are tested; holding the lock *at the moment of* `rename`/`unlink` is verified by code inspection rather than a lock probe inside `unlink`. |
| **Open-file & anchor integrity**: fails closed if `/proc` is unavailable; skips if `(dev, ino)` is open by this user's processes; verifies run's kept `checkpoint_<last>.pt` exists with unchanged `(dev, ino, size, mtime_ns)` before and after hashing. | **Yes** (`open_files`, `check`). | **Yes** (`open`, `open_unknown`, `anchor_gone`, `anchor_replaced`, `test_whatever_happens_while_a_file_is_hashed_is_seen_before_it_is_removed`, `test_the_real_open_file_listing_sees_a_file_this_process_holds_open`). |
| **Exact-inode atomic removal**: held `dfd` checked against directory inode + `realpath == normpath`; atomic rename to private name; inode/size/mtime_ns/nlink re-verified before `unlink`, else restored; `fsync(dfd)`. | **Yes** (`prune_manifest` removal block). | **Yes** (`test_a_file_put_under_the_name_at_the_last_instant_is_restored_not_removed`). |
| **No unrecorded removal**: `"removing"` tombstone (path, sha256, bytes, private name) written and `fsync`ed before rename/unlink; any journal failure raises `JournalError`, halts immediately, preserves `report["removed"]`, and exits 5 on CLI. | **Yes** (`log`, `JournalError`, CLI `return 5`). | **Mostly**: journal failures at 5 sync points tested (`test_a_journal_that_cannot_be_written_stops_the_run_and_the_report_still_says_what_went`); CLI exit code `5` itself is untested. |

---

### (B) Concrete defects in this code

- **BLOCKER:** None.
- **MAJOR:** None.
- **MINOR:**
  1. **`lifecycle.py` — `_QueueLocks.__init__` / `__enter__` (duplicate paths and partial-open fd leak):**
     - `self.paths = [q + ".lock" for q in sorted(queue_files)]` does not canonicalise/deduplicate queue paths. Passing the same queue twice under different spellings opens two fds to one `.lock` file and self-deadlocks `flock`, timing out and skipping every file (fail-closed).
     - If `os.open` raises `OSError` on the 2nd+ lock file inside `__enter__`, `__exit__` is not called and already-opened lock fds in `self.fds` remain leaked and locked for the process lifetime, causing subsequent iterations to time out (fail-closed, operational stall).
  2. **`family_manifest.py` — `current_decisions` (narrower scan & silent input omissions):**
     - Scans only the authorised `families` rather than all `manifest["families"]`; a late symlink placed in an unauthorised sibling family outside `reference_roots` would not be seen.
     - Ignores `notes["unreadable_directories"]`, `notes["too_large"]`, missing `reference_roots`, and a missing `milestones_file` (falling back to the manifest's stored milestones rather than failing closed if `milestones_file` or a reference root vanished).
  3. **`lifecycle.py` — `prune_manifest` (private-name check & restore rename):**
     - `os.path.lexists(os.path.join(os.path.dirname(p), private))` checks by path string rather than `os.lstat(private, dir_fd=dfd)`.
     - On mismatch restore, `os.rename(private, base, src_dir_fd=dfd, dst_dir_fd=dfd)` cannot use `RENAME_NOREPLACE` in stdlib Python, so if a *third* concurrent writer created yet another file at `base` during the microsecond between rename and restore, restoring `private` would overwrite it.
  4. **`lifecycle.py` — `open_files` (`/proc/<pid>/fd` only):**
     - Does not scan `/proc/<pid>/map_files`; a process that `mmap`ed a `.pt` file and closed its fd would not appear in `busy` (harmless to the running reader on ext4, and historical trees are idle during execution).
  5. **`tests/test_prune_manifest.py` (test coverage gaps):**
     - No test asserting `<queue>.lock` is held *during* `os.rename`/`os.unlink`, and no CLI test asserting exit code `5` on `journal_failed`.

---

### (C) Verdict

- **(i) Reasons `intermediate` + `optimizer_intermediate` on the HISTORICAL families: GO.**
- **(ii) Additionally `optimizer_last` on the HISTORICAL families: GO** (the deletion mechanics and invariants are equally sound; before authorising `optimizer_last`, the owner should confirm against the dry-run listing that no historical run beyond EU14 `s9@15000` and AFR7 `a6@11000`—already protected in `config/storage_milestones.json`—requires exact optimizer-state resumption, e.g. Mixed21/Mixed23 finals).

---

### (D) Residual risks for the owner

1. Dependencies recorded only on the other machine, in an unsearched binary/non-text format, inside a skipped/unreadable/linked directory, or by pathless shorthand (e.g. `s4@7000`) are invisible to `family_manifest.py` and rely on `config/storage_milestones.json` and your review of each family's dry-run list against its training record.
2. Retention decisions (`decisions_now`) are recomputed once at the start of `--execute`, not per file, so a new text record, symlink, or milestone created *during* a multi-minute deletion run will not stop files later in that run (unlike new queue entries, hardlinks, open handles, or file edits, which are re-checked per file).
3. Queue coordination assumes every queue writer honours `<queue>.lock` via `flock`; a tool or manual edit bypassing that lock file can race with the per-file check.
4. `open_files()` inspects only the current user's `/proc/<pid>/fd` entries (not root/other-user processes or unlinked-fd `mmap`s), so execution must remain on idle historical trees.
5. Authorising `optimizer_last` permanently removes AdamW momentum/variance state for every historical run whose optimizer is not listed in `config/storage_milestones.json`, hardlinked, symlinked, or referenced—model weights survive for evaluation and fresh fine-tuning, but bit-for-bit training continuation is no longer possible.

*(Not verified by this review: I reviewed the provided source, tests, policy, and milestones statically and did not execute `pytest` or any live machine commands.)*
