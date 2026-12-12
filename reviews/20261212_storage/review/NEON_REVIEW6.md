### (A) Safety Invariants Enforced at Removal Time

1. **Exact, tamper-evident owner authorisation (`prune_manifest`)**
   - *Invariant*: Execution refuses unless `manifest_sha256` matches the exact manifest bytes, `mode == "delete"`, `authorised` is non-empty, `families` and `reasons` are non-empty subsets of the manifest families and `GROUP_REASONS`, and the live pre-pass eligible set matches `expected_files`, `expected_bytes`, and `expected_set_sha256` (SHA-256 of sorted `path, dev, ino, bytes`).
   - *Enforcement*: **Enforced in code and tests** (`test_authorisations_that_do_not_fit_are_refused_before_anything_is_touched`, `test_a_different_set_of_the_same_count_and_size_is_not_the_approved_set`, `test_the_optimizer_of_the_last_step_needs_its_own_authorisation`).

2. **Host, privilege, freshness, and non-overwrite guards (`prune_manifest`, CLI)**
   - *Invariant*: Refuses if `host != platform.node()`, if running as root (`geteuid() == 0`), if manifest age is outside `[0, 24h]` on `--execute`, if `policy_protected` or `queue_files` is empty, if `journal` is omitted on `--execute`, or if `OUT.json` / `OUT.json.journal.jsonl` already exist.
   - *Enforcement*: **Enforced in code and tests** (`test_authorisations_that_do_not_fit_are_refused_before_anything_is_touched`, `test_command_line_dry_run_then_execute`).

3. **Keep-by-default classification and incomplete-run protection (`family_manifest.decide` + `prune_manifest`)**
   - *Invariant*: Only exact `checkpoint_<step>.pt`, `optim_<step>.pt`, or `optimizer_last.pt` can ever be marked `REMOVE`. Milestones, symlink targets (file or ancestor dir), hardlinks (`nlink > 1`), referenced files (including through extensionless symlinks to text records), `last` and `newest` checkpoints, `best*`, exports, unknown names, and *all* files of any run containing an empty or `< 90%`-of-largest checkpoint stub are `KEEP` and never enter `plan`.
   - *Enforcement*: **Enforced in code and tests** (`tests/test_family_manifest.py`, `test_kept_files_are_never_removed_whatever_the_authorisation_says`).

4. **Protected paths and out-of-scope campaign protection (`protected_match`, `storage_policy.json`)**
   - *Invariant*: Every candidate is checked against `policy_protected` (as written and `realpath`, with `~` expanded both ways); `storage_policy.json` protects `upb_native_r9/*`, `gap_cycle_*`, `upb_native/english24l/*`, `afrique*`, moved-aside paths, and archives.
   - *Enforcement*: **Enforced in code and tests** (`protected`, `protected_home`).

5. **File identity, confinement, symlink-free path, and held-directory unlink (`check`, `dfd` block)**
   - *Invariant*: Checked at pre-pass, pre-hash, post-hash, and finally through a held parent directory fd (`O_RDONLY | O_DIRECTORY | O_NOFOLLOW`): must be a regular file (`S_ISREG`) with exact manifest `(dev, ino, size, mtime_ns)`, `nlink == 1`, `realpath(p) == normpath(p)`, confined under family `root`, and unlinked via `os.unlink(basename, dir_fd=dfd)` only after verifying directory `(dev, ino)` and `stat(..., dir_fd=dfd)` match `before`.
   - *Enforcement*: **Enforced in code and tests** (`same_size_rewrite`, `other_size`, `relinked`, `symlink_instead`, `symlinked_parent`, and post-hash `modified`/`hardlinked`/`vanished`).

6. **Run anchor preservation (`check`)**
   - *Invariant*: Every removable file's run must have a `KEEP` `checkpoint_<run_last_step>.pt` anchor whose `(dev, ino, size, mtime_ns)` is unchanged at pre-pass, pre-hash, and post-hash.
   - *Enforcement*: **Enforced in code and tests** (`anchor_gone`, `anchor_replaced`, post-hash `anchor_removed`/`anchor_touched`).

7. **Fail-closed live-queue exclusion (`live_text`, `tree_in_use`, `named_live`)**
   - *Invariant*: Queues are re-read before and after every hash; any missing/unreadable/non-list queue fails closed (`None`). Every entry with `status != "PASS"` is live and blocks removal if it names the family tree (full, resolved, `~`, last two components, `$VAR/<tree>`, or non-generic tree name as path piece), the file, or its run directory tail.
   - *Enforcement*: **Enforced in code and tests** (all `live_*` cases, `queue_unreadable`, `queue_is_a_dict`, post-hash `queued`, tree- and run-matching tests).

8. **Fail-closed open-file exclusion (`open_files`, `check`)**
   - *Invariant*: `/proc/<pid>/fd` is scanned before and after every hash; missing `/proc` fails closed (`None`); any `(dev, ino)` held open by a process of this user is skipped.
   - *Enforcement*: **Enforced in code and tests** (`open`, `open_unknown`, post-hash `opened`, `test_the_real_open_file_listing_sees_a_file_this_process_holds_open`).

9. **Durable pre-unlink tombstoning and fail-stop on any journal failure (`prune_manifest`, CLI)**
   - *Invariant*: Before `os.unlink`, the file is hashed (cache-neutral via `posix_fadvise`), re-checked, and a `removing` JSONL tombstone (path, sha256, bytes, allocated, family, reason, anchor) is written, flushed, and `os.fsync`ed. Any `OSError` in any `log()` call raises `JournalError`, stopping the run immediately (nothing further is unlinked) while returning the report with `journal_failed` and CLI exit code `5`.
   - *Enforcement*: **Enforced in code**; `prune_manifest` is tested at 4 failure points (`start`, first `removing`, second `removed`, third `removing`), while CLI exit code `5` itself is untested (see Minor #4).

10. **Read-only dry run and non-mutating removal (`prune_manifest`)**
    - *Invariant*: Without `--execute`, no journal is created and nothing is unlinked; with `--execute`, files are only unlinked (never moved, overwritten, or truncated).
    - *Enforcement*: **Enforced in code and tests** (`test_dry_run_removes_nothing_and_execute_removes_exactly_what_the_dry_run_showed`, `test_command_line_dry_run_then_execute`).

---

### (B) Concrete Defects Found

No **BLOCKER** or **MAJOR** defects found in this revision for the stated environment and procedure.

- **MINOR 1** — `tools/storage/family_manifest.py` (`references`, bare/relative path resolution for symlinked records): When a symlink `p` under `--refs` points to a text record *outside* `--refs` and that target contains a bare filename (`checkpoint_00001000.pt`) or `../` relative path, `references()` resolves it against `d` (the symlink's directory) rather than `os.path.dirname(os.path.realpath(p))`. Only affects records whose real directory is not itself walked under `--refs` and whose mentions lack a distinctive tail.
- **MINOR 2** — `tools/storage/family_manifest.py` (`decide`, carried from round 5): Bare filenames resolved beside their record (`os.path.join(d, m)`) are still indexed into `by_tail`, so a bare mention in `fam1/a/run/best.json` can also keep `fam2/a/run/checkpoint_....pt`. Purely conservative (over-KEEP; cannot cause unintended deletion).
- **MINOR 3** — `tools/storage/family_manifest.py` (`decide`, stub check scope): The `< 90%` stub check inspects `checkpoint_<step>.pt` only, not `optim_<step>.pt`. If a run crashed while writing `optim_<last>.pt` after finishing `checkpoint_<last>.pt`, the run is not kept whole, so earlier `optim_<step>.pt` files remain `optimizer_intermediate` (final weights `checkpoint_<last>.pt` remain intact and kept).
- **MINOR 4** — `tests/test_prune_manifest.py` & `tools/storage/lifecycle.py` (`prune-manifest` CLI, carried from round 5): CLI exit code `5` on `journal_failed` has no test; additionally, if the journal fails due to `ENOSPC` on the same filesystem as `OUT.json`, `write_json(a[3], rep)` will raise `OSError` instead of returning `5` (all synced tombstones up to the failure remain on disk in the journal).

---

### (C) Verdict

- **(i) `intermediate` + `optimizer_intermediate` on the HISTORICAL families: GO.**
  All safety invariants and the four final conservative changes are properly enforced; no BLOCKER or MAJOR defects remain.
- **(ii) Additionally `optimizer_last` on the HISTORICAL families: GO** (from a safety-implementation standpoint, subject to the owner's dry-run review of which historical runs must remain optimizer-resumable).
  `optimizer_last` matches only exact `optim_<last|newest>.pt` and `optimizer_last.pt`, never model weights, enforces the same kept-anchor and removal-time invariants, and `config/storage_milestones.json` already pins the published EU14 and AFR7 optimizer states (`recipe_eu/s9/run/optim_00015000.pt`, `recipe_africa/a6/run/optim_00011000.pt`). If any other historical run (e.g. a Mixed21/Mixed23 final run whose weights are hardlinked but whose optimizer is not) should remain resumable with optimizer state, add its `optim_*.pt` to `storage_milestones.json` before generating the manifest.

---

### (D) Residual Risks for the Owner

1. References recorded only on the other machine, in unindexed/binary file types, in files over 64 MB, inside printed `unreadable_directories` or `linked_directories_not_walked`, or without a path (e.g. `s4@7000`) are unseen by `family_manifest.py` and rely on `storage_milestones.json` and checking the dry-run list against the training record.
2. `prune_manifest` does not share a lock with the queue runner, and POSIX `unlinkat` cannot atomically re-verify an inode across the millisecond journal `fsync` window, so execution must still occur only while no jobs are being queued or run in those historical trees.
3. `/proc/<pid>/fd` only sees open file descriptors of the owner's processes (not root-owned processes or files whose descriptor was closed while memory-mapped).
4. Because weight files are never opened, a non-atomic checkpoint write truncated above 90 % of the run's largest checkpoint (or a truncated `optim_<last>.pt` beside a complete final checkpoint) will not trigger the incomplete-run guard.
5. Authorising `optimizer_last` permanently forfeits exact optimizer-state resumption for every historical run whose final optimizer file is not referenced, hardlinked, symlinked, or pinned in `storage_milestones.json` (currently only EU14 and AFR7).
6. Every deletion is durably tombstoned in the journal before `unlink`, but if the filesystem holding `OUT.json` runs out of space or loses power before the parent directory is synced, the final JSON report may not be written and the journal itself is the authoritative record.

*Not verified in this turn*: This review is a static audit of the code, tests, policy, and milestones provided in the prompt; test suites were not executed and the live Linux worker trees were not inspected.
