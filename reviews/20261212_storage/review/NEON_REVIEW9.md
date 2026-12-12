### A. Round-8 dispositions verified in code

1. **Late dependency after recomputation — CLOSED for queue workers/tools; NOT CLOSED for non-queue processes (residual risk).**
   - `lifecycle.py` `prune_manifest()` acquires `_QueueLocks(queue_files, 60.0)` before `running_entries(queue_files)`, `decisions_now(body, sorted(fams))`, the entire removal loop, and `named_now(...)`, releasing in `finally: locks.__exit__(None, None, None)`.
   - Because `queue_worker.py` marks entries `RUNNING` under `<realpath(q)>.lock` and `prune_manifest` refuses if `running is None or running`, no queue job can run or start across recomputation and removal (assuming all queue files on the machine are passed). Processes outside the queues remain un-enforceable and are documented.

2. **Private-name / replacement race — CLOSED for queue workers/tools; NOT CLOSED as a general POSIX invariant (residual risk).**
   - The unlink sequence (`_move_noreplace`, `os.open(private, ...)`, `os.fstat(held)`, `os.unlink(private, dir_fd=dfd)`, post-unlink `os.fstat(held).st_nlink != 0`) is unchanged from Round 8 because POSIX has no unlink-by-inode.
   - Holding `_QueueLocks` with zero `RUNNING` entries closes it against queue workers/tools; against other same-user processes it relies on the single-session operational constraint.

3. **Reference discovery not fail-closed — NOT CLOSED.**
   - Oversized records (now streamed line by line with `max_bytes=None` in `references()`) and readable linked directories (queued via `todo.append(os.path.realpath(px))`) are fixed.
   - Two fail-open holes remain:
     1. **Broken, looping, and `EACCES` symlinks under `--refs` are silently skipped.** In `family_manifest.py` `references()`, Python's `os.walk` puts any symlink whose `entry.is_dir(follow_symlinks=True)` returns `False` (dangling links, symlink loops, links through unreadable parent directories) into `files`, not `dirs`. The loop then runs `if os.path.islink(p): targets.add(...); if not os.path.isfile(p): continue`, dropping the symlink completely—never adding it to `notes["linked_directories_not_walked"]`, `notes["too_large"]`, or `omissions_sha256`. The `if not os.path.isdir(rr): notes["linked_directories_not_walked"].append(root)` branch is therefore unreachable for pre-existing broken/inaccessible symlinks inside reference roots.
     2. **Scan errors are waivable via `omissions_sha256` and hidden from dry-run / stdout.** `omissions_sha256()` hashes actual scan failures (`too_large`, `unreadable_directories`, `linked_directories_not_walked`) together with routine `skipped_directories` (`.git`, `audio`, `__pycache__`, etc.) into one opaque hash. `prune_manifest` never refuses non-empty scan errors, and its dry-run `report` omits all four omission lists (reporting only `omissions_sha256`). Likewise, `family_manifest.py` `main()` prints only `len(body['skipped_directories'])`, not their paths. Any approval flow that copies `dry["omissions_sha256"]` into `auth["accepted_omissions_sha256"]` (as `approve()` in the test excerpt does) silently approves unreadable files/directories and unexpected skipped directories (e.g., `refs/blobs`).

4. **Temporary file truncation — CLOSED.**
   - Both `family_manifest.py` `main()` and `lifecycle.py` `write_json()` create `f"{path}.tmp.{os.getpid()}"` with `open(tmp, "x")` (`O_CREAT | O_EXCL`) and publish via `os.link(tmp, path); os.unlink(tmp)`. Neither truncates an existing temp file or overwrites an existing target (including a broken symlink).

---

### B. New defects / regressions and requested checks

1. **Silent drop of broken/looping/`EACCES` symlinks in the new linked-directory walk** (`family_manifest.py` `references()`, `for f in files:` `if not os.path.isfile(p): continue`) — detailed in A.3.
2. **Error/skip conflation and hidden `skipped_directories` in `omissions_sha256` + dry-run/stdout** (`family_manifest.py` `omissions_sha256()`, `main()`; `lifecycle.py` `prune_manifest()`) — detailed in A.3.
3. **`_QueueLocks` duplicate-path self-timeout and non-canonical lock order** (`lifecycle.py` `_QueueLocks.__init__`):
   - `self.paths = [os.path.realpath(q) + ".lock" for q in sorted(queue_files)]` neither deduplicates nor sorts *after* `realpath`.
   - If `queue_files` contains two aliases for the same queue (e.g., symlink + real path), `__enter__` opens two independent fds to the same lockfile; the second `flock` fails against the process's own first fd and times out after 60s. Sorting before `realpath` also breaks canonical lock order across processes using different aliases.
4. **`_QueueLocks.__enter__` partial-acquire FD/lock leak and broad `OSError` retry** (`lifecycle.py` `_QueueLocks.__enter__`, `prune_manifest()`):
   - `locks.__enter__()` is called outside the `try ... finally: locks.__exit__` block, and `__enter__` only cleans up on timeout—if `os.open` fails on a later lockfile or `KeyboardInterrupt` fires during `time.sleep(0.2)`, earlier locked fds remain open until process exit.
   - `except OSError:` retries permanent errors (not just `BlockingIOError` / `EAGAIN` / `EWOULDBLOCK`) for 60s.
5. **Checks with NO defect found:**
   - *Deadlock with `queue_worker.py`*: None; `prune_manifest` never waits on a worker while holding the lock, and `queue_worker.py` simply blocks on `flock` until the prune finishes.
   - *Lock never released*: Once `locks.__enter__()` returns, `try ... finally: locks.__exit__(None, None, None)` guarantees release on every exit path.
   - *Linked-directory walk termination*: Guaranteed; each walked `rr` is appended to `walked` and `_covered` halts on `rp == w`. (Edge case: if a `chmod 111` directory inside a walked root is unreadable, a symlink into a readable child under it is considered `_covered` and skipped, though the unreadable parent is recorded in `unreadable_directories`.)
   - *Line-by-line prefilter (`".pt" not in line and ".safetensors" not in line`)*: Exact; `NAME` cannot span newlines and every match ends literally in `.pt` or `.safetensors`, so it loses no reference that the prior code found. (Minor: a multi-GB single-line file without newlines still buffers one full line in memory; `MAX_RECORD_BYTES` and the "at most 64 MB" docstring line are now stale.)

---

### C. Verdict

- **(i) `intermediate` + `optimizer_intermediate`:** **NO-GO**
- **(ii) Those plus `optimizer_last`:** **NO-GO**

#### Exact changes required for GO (both (i) and (ii))

1. **`family_manifest.py` `references()` (`for f in files:`):** when `os.path.islink(p)` and `not os.path.isfile(p)`, probe `os.stat(p)` and on `OSError` append `p` to `notes["linked_directories_not_walked"]` so broken, looping, and `EACCES` symlinks are recorded instead of silently skipped.
2. **`family_manifest.py` `current_decisions()` & `main()`, and `lifecycle.py` `prune_manifest()`:**
   - Fail closed unconditionally on execute (NOT waivable by `accepted_omissions_sha256`) if any of `records_too_large_or_unreadable`, `unreadable_directories`, or `linked_directories_not_walked` is non-empty—both in the manifest `body` AND in the recomputed `now` scan (return them from `current_decisions()`, e.g. under `"__scan_errors__"`).
   - Print every path in `body["skipped_directories"]` in `family_manifest.py` `main()` and include `skipped_directories` in `prune_manifest()`'s dry-run `report`, so `accepted_omissions_sha256` represents only reviewed `SKIP_DIRS`.
3. **`lifecycle.py` `_QueueLocks`:**
   - Deduplicate and sort after `realpath`: `self.paths = sorted({os.path.realpath(q) + ".lock" for q in queue_files})`.
   - Wrap `__enter__`'s acquisition loop in `try: ... except BaseException: self.__exit__(None, None, None); raise` and retry only `BlockingIOError` (or `e.errno in (errno.EAGAIN, errno.EWOULDBLOCK)`).
4. **Additional condition for (ii) (`optimizer_last`):** No separate code change beyond 1–3 (`optimizer_last` is already an explicit `auth["reasons"]` entry); the owner must deliberately include `"optimizer_last"` in `auth["reasons"]` accepting permanent loss of exact optimizer-state resume for those finished runs' last steps.

#### Residual risks the owner must accept (not defects)

- **Queue completeness:** The caller must pass *every* active queue file on the machine in `queue_files`; unlisted queues or detached orphan job subprocesses are outside the lock/running check.
- **Single-session discipline:** Any non-queue same-user process (another terminal, manual command, cron) can still introduce a late dependency or win the microsecond POSIX `unlinkat` race on `private`.
- **Root-owned open handles:** Processes whose `/proc/<pid>/fd` cannot be inspected evade `open_files()`.
- **Unindexed references:** References stored only on another machine, in non-`TEXT_EXT` files (e.g. binary/SQLite/extensionless files), without a path (`s4@7000`), or added later inside an owner-accepted `SKIP_DIRS` directory remain unseen.
- **Crash / power-loss window:** Power loss between `os.unlink` and `os.fsync(dfd)` (or before journaling `"removed"`) can leave filesystem and journal state divergent.
- **Lock hold duration:** Queue workers and queue editors will block on `<queue>.lock` while bulk SHA-256 hashing runs.

---

**Not verified:** Static review of the provided code and test excerpt only; no tests, worker checks, real manifests, or `--execute` runs were executed.
