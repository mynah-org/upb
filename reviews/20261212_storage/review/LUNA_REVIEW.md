I would not authorize the first `--execute` today. There are multiple independent deletion and provenance failures.

1. **BLOCKER — real dependencies are discarded by `OWN_LINE`.**  
   `family_manifest.py:84,110-112`, `references()`. The filter rejects an entire line containing `resumed from`, `saved`, `wrote`, etc. A child record such as `resumed from /old/parent/run/checkpoint_0007000.pt` is therefore ignored, even when it names another run’s required parent. That parent can become `REMOVE:intermediate`.

2. **BLOCKER — reference resolution is incomplete and does not fail closed.**  
   `family_manifest.py:61,96-123,145-158`. References using `s4@7000`, a bare filename, a different absolute mount prefix, an unsupported filename form, or a record outside `--refs` are not associated with the checkpoint. A child referring to `/scratch/.../checkpoint_7000.pt` while the current file is under `/mnt/...` can cause removal. Leading `~` works only for the executing user’s resolvable home; it is not a cross-machine identity mechanism.

3. **BLOCKER — the inventory threshold hides genuine dependencies.**  
   `family_manifest.py:104-118`. A queue or manifest naming 91 checkpoints is classified wholly as an inventory, so none of its names preserve a parent. The record is reported, but the tool still emits removable files; it should fail closed or retain every ambiguous reference.

4. **BLOCKER — a “run” is incorrectly defined as one directory, and “last” is merely the largest filename.**  
   `family_manifest.py:147-159`. If multiple runs share a directory, only the greatest numbered checkpoint is treated as last; an earlier run’s final or published checkpoint can be removed. A published checkpoint followed by a failed continuation is also removable unless the milestone list is exact and complete.  
   `--min-mb` makes this worse: if the true latest checkpoint is below the threshold but its optimizer is above it, the older checkpoint becomes `last` and `optim_<true-latest>.pt` becomes `optimizer_intermediate`.

5. **BLOCKER — symlinked selections are invisible.**  
   `family_manifest.py:68-80,165-176`. A regular `best_checkpoint.pt` is retained, but `best_checkpoint.pt -> checkpoint_0007000.pt` is skipped. The target has no additional hardlink count and may be classified as an intermediate, leaving a dangling best link. Real hardlinks are conservatively safe: `links > 1` and the prune-time `st_nlink != 1` check retain them.

6. **BLOCKER — the manifest is not bound to current references, policy, or the exact approved group.**  
   `family_manifest.py:215-223`; `lifecycle.py:305-314`. A child configuration or provenance record added after manifest generation is never re-read. The authorization names only families and broad reasons, not the exact reviewed paths, policy digest, or queue snapshot. An approval of one group report can therefore authorize every matching `REMOVE` row in that family. Ordinary edits to the manifest itself are correctly rejected by the SHA-256 check; the remaining scope is the problem.

7. **BLOCKER — the realpath check is vulnerable to TOCTOU deletion outside the family.**  
   `lifecycle.py:318-369`. After `realpath(p)` passes, a concurrent process can replace a parent directory with a symlink or mount before `os.unlink(p)`, causing deletion outside the family. A final path can also be replaced after `st2` and before `unlink`, deleting a newly created checkpoint. `realpath` does not establish a mount boundary.

8. **BLOCKER — one-second manifest mtimes permit changed files to be deleted.**  
   `family_manifest.py:80`; `lifecycle.py:342`. The manifest stores `int(st_mtime)`. An intermediate can be overwritten in place with the same size during the same second, or have its mtime restored, while retaining the same inode. The prune accepts it and deletes the new contents.

9. **BLOCKER — queue and open-file checks are neither exact nor atomic.**  
   `lifecycle.py:281-291,337-359`. `p in live` is a raw substring test: queue entries using `~`, relative paths, run/step notation, escaped filenames, or another canonical path are missed. A valid JSON object rather than a list silently yields no live entries. A queue can become live after `live_text()` returns.  
   `open_files()` also ignores per-process `/proc` errors and returns a partial set, and a process can open the file after the scan. These checks require coordination with the queue/worker lock, not a snapshot.

10. **MAJOR — anchor validation is too weak.**  
    `lifecycle.py:319-355,377-385`. A missing or `REMOVE`-classified last checkpoint correctly produces no anchor and skips that run. However, an existing anchor is checked only by device/inode/size; same-size content changes, mtime changes, mode changes, and later anchor replacement are not detected. Shared-directory misidentification also affects anchors.

11. **MAJOR — execution is not transactional and the report is not durable.**  
    `lifecycle.py:362-374,389-396`. If hashing, stat, unlink, or the process itself fails after earlier deletions, the CLI may write no report or tombstones for already removed files. `freed_bytes` is based on stale manifest `st_blocks`, not actual blocks freed. The group estimate and execution report can therefore disagree substantially.

12. **BLOCKER — the ad-hoc group generator is not safe input to authorization.**  
    `PROMPT.md:868-918`. It:

    - chooses the lexicographically last manifest without validating freshness or existence;
    - merges two manifests without recording their hashes;
    - ignores all queue-read errors (`except Exception: pass`);
    - uses the same weak substring live test;
    - checks protected paths only lexically, not through `realpath`;
    - does not apply anchor or current-file validation;
    - overwrites prior group reports without provenance.

    An unreadable queue can therefore make live files appear removable in the approval report. The later prune may skip them, but the approval set itself is untrustworthy.

13. **BLOCKER — snapshot source identity can change undetected, and the sidecar check is broken.**  
    `make_snapshot.py:463-484,492-494`. The tool checks an existing source index for `full_sha256`, but the index it creates stores `source_sha256`; its own sidecar is consequently never validated. The source is checked only by size and nanosecond mtime, without a post-read hash or inode/device check. A replacement with the same metadata can be loaded while the index still names the previous source. This matters because the documented workflow permits deleting the source after the snapshot proof.

14. **MAJOR — snapshot proof is not full tensor/state identity.**  
    `make_snapshot.py:438-447,501-529`.

    - The float/complex branch itself is sound for ordinary dense tensors: non-complex tensors use raw bytes, and complex tensors use real/imaginary bytes.
    - `contiguous()` removes stride, storage-offset, and aliasing information. A source with tied/shared tensors and a snapshot with cloned tensors can have identical digests while differing in update semantics.
    - `check()` proves only self-consistency of the snapshot and sidecar. A modified snapshot with correspondingly modified embedded metadata and index can pass; it does not prove relation to the deleted source.
    - Arbitrary non-tensor state is compared through Python `==`, not a canonical serialization. Unsupported tensor types generally raise rather than fail cleanly.

15. **MAJOR — the supplied tests do not cover the dangerous paths.**  
    Missing coverage includes:

    - external dependency lines containing `resumed from` or `saved`;
    - `s4@7000`, bare names, different mount prefixes, symlinked reference roots, omitted reference roots, and oversized text records;
    - multiple runs sharing one directory;
    - latest checkpoints below `--min-mb`;
    - symlinked best/exported/evaluated weights;
    - parent-directory symlink swaps, mount swaps, final-path replacement, and same-size/same-second modifications;
    - queue transitions, relative/tilde/escaped queue paths, valid-but-wrong queue shapes, partial `/proc` visibility, and mmap-only users;
    - same-size anchor mutation;
    - partial deletion/report loss;
    - policy/auth/group-manifest binding;
    - all snapshot behavior—there are no snapshot tests in the supplied test files;
    - the ad-hoc group generator itself.

Before any removal, I would fix findings 1–9, 12, and 13, plus the anchor, reporting, and snapshot-proof issues if those workflows are used. Then regenerate manifests and groups, bind authorizations to exact hashes and file sets, run mutation/concurrency tests, and independently review the final revision.

After those blockers are fixed and the final evidence is checked, I would allow only a small canary `--execute` on a newly generated group—not the planned 400-file run immediately. I would not allow any execution now. This was a source review only; I did not execute the tools or validate behavior on either worker.