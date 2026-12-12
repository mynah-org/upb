## (0) Previous MAJOR findings

1. **Stale retention picture: NOT CLOSED.** `decisions_now()` runs once before deletion, so it catches records, links, or milestones added before that scan. It does not prevent one being added afterward, before a later unlink. The test only covers additions between dry-run and execution.

2. **Replacement under the same name: NOT CLOSED.** The test covers replacement before `os.rename()`, but the code still uses ordinary `os.rename()` and `os.unlink()` without a directory lock or no-replace primitive. A file can appear at the private name after `lexists()`, or replace the private inode after `got = os.stat(...)`; the code can then overwrite or unlink that unrelated file.

## (A) Safety invariants

| Invariant | Code | Tests |
|---|---|---|
| Only the authorized manifest, families, reasons, host, age, policy, queue, and journal are used | Mostly enforced | Covered by authorization and CLI tests |
| Execution removes exactly the dry-run set | Enforced for the measured set using count, allocated bytes, and set hash | Covered, including equal-sized set substitution |
| Published, milestone, referenced, hardlinked, symlink-target, best, newest, last, unknown, and stub files are retained | Enforced for recognized inputs; unreadable, unsupported, oversized, and other-machine references are only reported, not fail-closed | Representative cases are covered, not completeness |
| Candidate is regular, has the manifest device/inode/size/mtime/link count, has no symlink path, is inside the family root, and is not protected | Checked repeatedly, but not atomically through unlink | Broadly covered by stop-condition tests |
| Live or malformed queues prevent removal; queue locks cover the final check/removal | Enforced only for cooperative queue writers | Queue forms, statuses, malformed queues, and busy locks are tested |
| Candidate is not open and the kept last checkpoint is unchanged | Snapshot checks are present, but another process can open/change them afterward | Tested before/after hashing, not after the final check |
| Dependency picture is current at removal time | **Not fully enforced**: recomputation is a one-time, unlocked scan | Only pre-execution dependency changes are tested |
| Journal tombstone is durable before unlink and errors stop or record the run | Largely enforced | Journal failure points and per-file errors are tested |
| No unrelated file is overwritten or unlinked | **Not enforced**: ordinary `os.rename()` can overwrite and `os.unlink()` is not compare-and-delete | No collision/race test |

## (B) Concrete defects

1. **MAJOR — dependency race**  
   Location: `prune_manifest()`, `decisions_now()` call and subsequent removal loop.

   After `decisions_now()` finishes, a record, symlink, or milestone can be created naming an approved checkpoint. The per-file `check()` does not recompute dependencies, so the checkpoint can still be hashed, journaled, and removed.

2. **MAJOR — private-name and restore-name TOCTOU**  
   Location: the `lexists()` / `os.rename()` / `os.stat()` / `os.unlink()` sequence.

   `os.rename(base, private)` may overwrite a file created at `private` after the existence check. Even after the private inode is verified, another process can replace it before `os.unlink(private)`, causing an unrelated file to be deleted while the journal records the original checkpoint’s hash. Likewise, the “restore” rename can overwrite a new file placed at the original name.

## (C) Verdict

(i) **NO-GO** for `intermediate` and `optimizer_intermediate`.

(ii) **NO-GO** when `optimizer_last` is included.

Required changes:

- Hold an exclusive lifecycle/write lock covering the family trees, reference roots, and milestone files from the final dependency scan through all deletions; require writers and queue workers to honor it.
- Recompute dependencies under that lock.
- Use a no-replace rename primitive and never overwrite during restoration; if a destination exists, leave the file in place and record a skip.
- Protect the private-name verification and unlink with the same directory/write lock, or use an equivalent atomic compare-and-remove mechanism.
- Add race tests for dependencies appearing after `decisions_now()`, private-name replacement, and restore-name collisions.

The optimizer-last scope additionally requires confirming every proposed last optimizer against the training record; the two published optimizer states listed as milestones are protected, but the code cannot prove that the list is complete.

## (D) Residual risks

References in unsupported file types, oversized/unreadable records, other machines, or run-and-step notation remain unseen and require manual training-record review. `open_files()` can miss descriptors held by inaccessible root-owned processes. Directory `fsync()` failure is reported but is not fatal, so power loss can leave recovery ambiguity. No tests were executed here; this is a source and embedded-test review only.