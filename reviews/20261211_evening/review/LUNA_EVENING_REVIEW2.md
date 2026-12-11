Yes — I can see the `END OF INPUT` marker and the file count `(12)`.

## Findings

1. BLOCKER — `tools/storage/lifecycle.py`, `collect_refs` / `prune`

Scenario: a pending job names `runs/model with space.pt`, `runs/model.pt` relatively, or a Unicode/symlink/hardlink alias. `PATH_RE` misses it; a stale `refs.json` also remains valid after a queue status changes to `PENDING` → the file is classified as removable and deleted.

Minimal fix: parse structured path fields, normalize absolute paths, track `(device, inode)` aliases, and lock/rebuild references atomically immediately before pruning.

2. BLOCKER — `lifecycle.py`, `propose`

Scenario: an unreferenced `REBUILDABLE` cache and a `REDUNDANT` copy have the same hash. The cache is selected as the redundant file’s `retained` copy, but is also emitted as a `REBUILDABLE` deletion → `prune` can delete both copies.

Minimal fix: construct the complete deletion set first; only select retained copies that are guaranteed not to be deleted.

3. HIGH — `lifecycle.py`, `prune`

Scenario: a file is replaced with another same-size file within the same second, or its contents change while its integer mtime remains unchanged → size/mtime checks pass and the new file is unlinked.

Minimal fix: compare device, inode, nanosecond mtime, ctime, and hashes; hold a directory/queue lock across validation and unlink.

4. HIGH — `lifecycle.py`, `prune`

Scenario: a proposal item is labelled `REBUILDABLE` but its current path matches a policy rule whose class is `PROTECTED`; or `prune` is run without `--policy` → only the proposal’s class is trusted and the protected file is removed.

Minimal fix: bind the complete policy and its digest to the proposal, then reclassify every item during prune. Never make policy validation optional.

5. HIGH — `lifecycle.py`, `open_paths`

Scenario: a process opens `/data/a`, while the proposal names a hardlink `/data/b`; or `/proc` is unavailable → the open-file check misses the file and pruning proceeds.

Minimal fix: check open files by inode, fail closed when open-file state is unavailable, and coordinate with job writers.

6. MEDIUM — `lifecycle.py`, `match`

`fnmatch.fnmatchcase` lets `*` cross `/`.

Scenario: policy glob `/tmp/cache/*` matches `/tmp/cache/nested/checkpoint.pt` → nested files can be classified as rebuildable even when the policy author intended one path component.

Minimal fix: implement segment-aware globbing or explicitly require `**` for recursive matches.

7. MEDIUM — `lifecycle.py`, `duplicates`

Scenario: a sparse 1-TiB file and a dense 1-TiB file have identical logical bytes → they are treated as exact duplicates, potentially deleting the sparse representation and replacing a few KiB of allocation with 1 TiB. Files changing during hashing can also produce stale or mixed hashes.

Minimal fix: verify metadata before and after hashing, retry changed files, and account for sparsity/allocated bytes when choosing the retained copy.

8. HIGH — `lifecycle.py`, `verify`

Scenario: an archive contains an unexpected symlink, hardlink, empty directory, or other non-regular member → `if not m.isfile(): continue` ignores it and verification can report `COMPLETE`. A truncated tar stream can instead raise an uncaught exception rather than return `FAILED`.

Minimal fix: compare every member type, reject duplicate/unexpected members, record empty directories and link targets, and convert tar/zstd errors into a structured failure.

9. LOW — `lifecycle.py`, `guard`

Scenario: `guard OUT.json -1` reports healthy even when no space is available, because negative needs are accepted.

Minimal fix: require finite, nonnegative need/reserve/warn values. The normal `f_bavail` calculation and reserve comparison are otherwise sound.

10. BLOCKER — `tools/coordinator/broker.py`, `main`

Scenario: the broker hashes and approves plan version A, then the plan file is replaced with version B before `json.load(plan_p)` → entries from unapproved B are sent to `qadd`, while the log records A’s approved digest.

Minimal fix: read the plan bytes once, hash and parse those same bytes, and lock the plan during release.

11. HIGH — `broker.py`, `select`

The budget-guard requirement is only a substring test.

Scenario: a GPU command contains `echo budget_guard.py` in a comment/preflight, or its ID ends in `-GATE` → it passes without executing a guard. JSON `NaN`/`Infinity` values also pass the numeric checks and can defeat disk comparisons.

Minimal fix: validate finite numbers and use a structured, allowlisted launcher that invokes the exact guard executable and arguments.

12. HIGH — `broker.py`, release sequence

Scenario: two broker processes read the same queue and budget, both pass the checks, then both call `qadd` → duplicate entries or budget overrun.

Minimal fix: use one lock/transaction spanning queue read, budget reservation, and atomic qadd; recheck IDs at commit time.

13. MEDIUM — `broker.py`, `peer_refresh` / `qadd`

Scenario: an unapproved release is refused, but `peer_refresh` has already modified its snapshot; or `qadd` partially changes the queue and returns nonzero → exit 4 does not mean “nothing changed.”

Minimal fix: make refresh read-only/staged and require qadd to be atomic with verified rollback or postcondition checking.

14. LOW — `broker.py`, `approved`

Scenario: an owner writes `digest  # revoked` intending a comment → the line is accepted as an approval identity.

Minimal fix: use strict canonical parsing and reject inline comments or malformed identities.

15. HIGH — `tick.sh`

Scenario: `$HOME` has sufficient space but the actual result filesystem is full → the tick passes its disk check and starts work. Also, a failing `git status` can produce empty output and be treated as a clean tree.

Minimal fix: check every output filesystem and require `git status` itself to exit successfully.

16. MEDIUM — `tick.sh`, digest construction

Scenario: `UPB_TICK_QUEUES="/path/with space/q.json"` is word-split, or a glob expands differently → the digest does not represent the queue reliably. Conversely, changing a queued command while ID/status remain unchanged does not change the digest.

Minimal fix: use a real array/read loop and hash the complete canonical queue fields relevant to the agent.

17. MEDIUM — `tick.sh`, failure accounting

Normal agent failures are counted, but state writes are unchecked.

Scenario: after an agent failure, the state directory becomes unwritable → `failures` is not persisted; after the second failure, `PAUSE` also cannot be written → later ticks retry indefinitely.

Minimal fix: write state atomically and fail closed if accounting or pause persistence fails. The lock and ordinary daily-cap logic are otherwise reasonable.

18. HIGH — `experiments/r9/next/eos_label_dump.py`, `label`

Scenario: `ref=[1,2,3,4]`, hypothesis `[1,2,3,9]`. The final phone is substituted, but `errors_to_end / len(ref) == 0.25` and `hyp_index` is non-null → the item receives a confident label with `last_phone_exact=False`.

Minimal fix: reject non-exact alignment of the final expected phone, or require a separate strict boundary-confidence criterion.

19. HIGH — `eos_label_dump.py` / `eos_replay.label_item`

Scenario: recognizer end is `1.00s`, energy end is `0.51s` → the item is accepted with `[0.51, 1.00]`, allowing a stop label almost half a second too early. A cut item whose babble later emits the missing final phone can also be accepted.

Minimal fix: reject or censor substantial recognizer/energy disagreement, and exclude `non_speech_tail` items from training until separately validated.

20. MEDIUM — `eos_label_dump.py`, `align_last`

Scenario: `ref=[1,2,1]`, `hyp=[1,1,2,1]`. An early and late alignment have equal cost; the earliest exact match is chosen → the content end can be labelled before the actual final phone. The full edit matrix is also `O(len(ref) * len(hyp))`, including the entire babble tail.

Minimal fix: detect ambiguous endpoint alignments and reject them; use a rolling/banded alignment implementation.

21. HIGH — `make_night5_entries.py`, `rel_parent` / XZS / P2H dependencies

The release conditions in `NIGHT_PLAN.md` are advisory, not enforced.

Scenario: the canary is not `STOPPED_EARLY`, or necessity has not been read, but the prior queue entry is merely final and the required files exist → REL1/REL2 or P2H can be released and run.

Minimal fix: add explicit PASS-only gate entries whose preflight verifies the canary status, required evidence, and human decision artifacts.

22. HIGH — `make_night5_entries.py`, failure status lists

`PARENT_FAIL` and fetch `fail_statuses` omit plausible outcomes such as `TIMEOUT`, `OOM`, `CANCELLED`, generic `FAIL`, or `SKIPPED`.

Scenario: a parent times out → its dependent gate does not see an accepted terminal failure and the lane remains blocked.

Minimal fix: centralize exhaustive terminal-status handling and test every failure outcome.

23. HIGH — `make_night5_entries.py`, peer fetch chain

Each fetch can wait up to 25,200 seconds, with a queue timeout of 30,000 seconds, and fetches/panels are serialized.

Scenario: the first worker-2 checkpoint is absent → the first fetch waits for hours and prevents all later peer fetches and panels from progressing.

Minimal fix: use short polling with `SKIPPED`/`INCONCLUSIVE`, or make fetches independent and non-blocking.

24. MEDIUM — `NIGHT_PLAN.md`, reading rules

A confidence interval spanning zero is used to say relational features “suffice,” and being inside a three-seed spread is treated as replication across parents. The XZS “both keep” rule also attributes performance specifically to remaining emphatics without excluding other explanations.

Minimal fix: use predeclared equivalence/non-inferiority margins and report “no detectable difference” when appropriate; limit causal claims to what the controls identify.

25. LOW — `tests/test_night5_entries.py`, option coverage

The explicit `NOZD` and `NOZS` strings are internally consistent: each excludes its held-out pairs from the twin list. However, the imported `NOZ` used by REL1/REL2 is not checked exactly.

Scenario: `day.NOZ` regresses to include `zˤ:z` → the held-out evaluation uses the wrong twin list while all current tests pass.

Minimal fix: assert exact parsed exclude/twin-pair sets for `NOZ`, `NOZD`, and `NOZS`.

## Verdicts

- `tools/storage/lifecycle.py` — BLOCKED for destructive use.
- `tests/test_storage_lifecycle.py` — INSUFFICIENT. It exercises real temporary-directory deletions and simple rechecks, but not stale references, path parsing, races, retained-keeper deletion, sparse/mutating files, symlinks, or malformed archives.
- `config/storage_policy.json` — No direct unsafe removable class is apparent, but its semantics are unsafe with the current recursive matcher.
- `docs/storage.md` — MISLEADING where it promises race-free reference checks and complete archive verification.
- `tools/coordinator/broker.py` — BLOCKED until plan immutability, atomic release, and structured guard validation exist.
- `tools/coordinator/tick.sh` — NOT READY. The same-state lock, stable digest design, and daily cap are good on normal paths, but filesystem and fail-safe gaps remain.
- `tests/test_broker.py` — INSUFFICIENT; it does not exercise races, inline approval tricks, non-finite values, partial qadd, mount mismatch, or state-write failures.
- `experiments/r9/next/eos_label_dump.py` — BLOCKED for generating training labels until final-phone exactness and endpoint ambiguity are fixed.
- `tests/test_eos_label_dump.py` — INSUFFICIENT; it explicitly permits a non-exact final phone in one case.
- `experiments/r9/next/make_night5_entries.py` — NOT READY for unattended execution.
- `tests/test_night5_entries.py` — INSUFFICIENT; static dependency checks do not validate release gates, timeout statuses, fetch behavior, or all option lists.
- `reviews/20261211_evening/NIGHT_PLAN.md` — NOT READY as a scientific decision contract because several rules over-interpret non-equivalence evidence.

To make the broker’s “only path” an actual access control, run the agent under a separate Unix UID and make queue files writable only by the broker/owner UID via filesystem permissions or ACLs.