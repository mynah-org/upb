A. Round-8 points

1. Late dependency — CLOSED only for queue workers/tools; NOT CLOSED generally. Locks are acquired before recomputation and held through removal and the final scan ([PROMPT9.md:813](reviews/20261212_storage/review/PROMPT9.md:813), [PROMPT9.md:925](reviews/20261212_storage/review/PROMPT9.md:925)). Manual or non-queue writers remain outside the invariant ([PROMPT9.md:707](reviews/20261212_storage/review/PROMPT9.md:707)).

2. Private-name race — CLOSED under that same queue/one-session condition; NOT CLOSED as a general POSIX invariant. The no-replace rename and held-inode check are present ([PROMPT9.md:659](reviews/20261212_storage/review/PROMPT9.md:659), [PROMPT9.md:869](reviews/20261212_storage/review/PROMPT9.md:869)).

3. Reference discovery — NOT CLOSED. Unfollowable symlinks in `files` are silently skipped ([PROMPT9.md:202](reviews/20261212_storage/review/PROMPT9.md:202)). Nonempty omissions are merely authorized by an opaque hash ([PROMPT9.md:243](reviews/20261212_storage/review/PROMPT9.md:243), [PROMPT9.md:810](reviews/20261212_storage/review/PROMPT9.md:810)).

4. Temporary-file truncation — CLOSED. Exclusive per-process creation plus no-replace linking prevents overwriting ([PROMPT9.md:470](reviews/20261212_storage/review/PROMPT9.md:470)).

B. New defects

- Broken, looping, or inaccessible symlinks can disappear from the reference scan without entering the omission identity.
- `omissions_sha256` hashes only omission paths, not their contents or metadata. A new reference inside an already-skipped directory can therefore remain invisible ([PROMPT9.md:243](reviews/20261212_storage/review/PROMPT9.md:243)).
- `_QueueLocks` neither deduplicates aliases nor sorts after resolving them; acquisition failures or interrupts can leak already-held descriptors ([PROMPT9.md:630](reviews/20261212_storage/review/PROMPT9.md:630)).
- No line-prefilter regression: `NAME` only matches `.pt`/`.safetensors`, so the new prefilter loses no match the previous code could find. Linked-directory loops terminate via `_covered`. There is no worker deadlock; workers block until the prune releases the queue lock.

C. Verdict

- `intermediate` + `optimizer_intermediate`: **NO-GO**
- Those reasons plus `optimizer_last`: **NO-GO**

Exact changes for GO:

1. Record every unfollowable symlink and make unreadable/oversized/unwalkable reference material a hard execution refusal.
2. Either fail closed on all nonempty skipped-directory omissions, or bind them to a reviewed, content-stable snapshot; the current path-only hash is insufficient.
3. Deduplicate and resolve queue locks before sorting, clean up on every `BaseException`, and retry only lock-busy errors.

After those changes, case (i) can be GO with every active queue supplied, no `RUNNING` entry, and a clean reference scan. Case (ii) additionally requires explicit owner authorization for `optimizer_last`.

Residual risks: references on other machines or unsupported file types, unlisted queues/orphan processes, inaccessible root-owned descriptors, non-queue writers, and power loss around unlink/journaling.

Not verified: no worker-side tests, real manifests, or first `--execute` were run.