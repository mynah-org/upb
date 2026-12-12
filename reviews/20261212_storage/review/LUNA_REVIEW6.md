## A — Safety invariants

| Invariant | Code/tests |
|---|---|
| Only authorized families/reasons and the exact approved set may be removed; same host, recent manifest, non-root, protected policy, queue, and journal are required. | Enforced by code; authorization, host, age, root, set-count/bytes/hash tests cover it. |
| Milestones, references, symlink targets, hardlinks, best/export/unknown files, newest/last checkpoints, and incomplete runs survive. | Correctly classified by `family_manifest.py` and tested, but only for the manifest snapshot. `prune_manifest` trusts those decisions and does not revalidate current references, links, or milestones. |
| Candidates remain regular, unchanged, single-name files inside the family and outside protected paths. | Mostly enforced and tested, but the final filename-to-unlink interval remains racy. |
| Live or uncertain queue work prevents deletion, including current campaign trees. | Queue parsing/status/path matching and fail-closed behavior are tested. No atomic queue lock or complete-queue binding is enforced. |
| A run’s kept final checkpoint remains unchanged and open files prevent deletion. | Enforced at each check and tested; not protected against a concurrent change after the final check. |
| Every deletion is hashed and journaled durably before unlink; journal failure stops further deletion. | Runtime behavior is implemented and failure points are tested. Power-loss durability and the CLI exit-code path are not fully tested. |
| Dry-run mode performs no deletion or mutation. | Enforced and tested. |

## B — Defects

1. **MAJOR — stale retention/reference snapshot** — `family_manifest.py:184-239`, `lifecycle.py:621-686`. After the dry run, a new symlink, reference record, or milestone can name an otherwise removable checkpoint. Its inode, size, mtime, and eligible-set hash remain unchanged, and execution never rescans those inputs, so the file is removed despite now being required. The tests create references before the manifest, not between dry run and execution.

2. **MAJOR — final unlink TOCTOU** — `lifecycle.py:680-686`. After `here` is checked, another process can replace the basename with a published or milestone file; `os.unlink(..., dir_fd=dfd)` then removes the replacement. The held directory descriptor protects directory traversal, not the filename between `stat` and `unlink`. No test covers replacement in this final interval.

## C — Verdict

**NO-GO for historical families for `intermediate` + `optimizer_intermediate`.**

**NO-GO for historical families when `optimizer_last` is added as well.** The same deletion-path defects apply to all three reasons.

Required changes:

- At execution, regenerate or validate a fresh retention/dependency snapshot, including reference roots, milestone inputs, symlink topology, and unreadable/omitted records; refuse unless it exactly matches the approved snapshot.
- Acquire an exclusive storage/queue mutation lock through the final checks and unlink, or use an atomic identity-safe deletion mechanism.
- Add regression tests for late references/symlinks/milestones and post-final-check filename replacement.

## D — Residual risks

Reference discovery remains intentionally incomplete for unsupported, oversized, unreadable, linked-directory, cross-machine, and pathless run-step records, so the owner must inspect those notes and training records. Queue matching is textual and depends on every queue file being supplied and on the worker lock being honored. The size heuristic and mtime-based newest selection remain conservative but can be ambiguous. Journal recovery after power loss is not fully established because directory-entry durability is not tested. No real historical-machine execution or deletion was verified.