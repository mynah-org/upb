### Second-round FIX FIRST status

1. **Directory fsync after quarantine / power-loss states of a retry — CLOSED**
   - `upbn/resume_checks.py:154-159` (`quarantine_incomplete_checkpoint_artifacts` fsyncs `Path(path).parent` before `publish_checkpoint` starts; `upbn/checkpoint_publication.py:145` also fsyncs after `_quarantine_stale_temporary`).
   - Verified by `tests/test_checkpoint_publication.py:206-227` (quarantine fsync precedes `before_checkpoint_write`), `tests/test_resume_checks.py:171-177`, and `tests/test_checkpoint_publication.py:324-344` (F10 directory states).

2. **Unique temporary names + exclusive run-directory lock recognising a dead holder without manual deletion — CLOSED**
   - Unique per-attempt temp names: `upbn/checkpoint_publication.py:171-173` (`<pid>.<uuid4hex>`), matched and quarantined in `upbn/resume_checks.py:76,78,117-120`, tested in `tests/test_checkpoint_publication.py:186-203`.
   - Exclusive run lock: `upbn/run_lock.py:36-110` (`fcntl.flock(LOCK_EX | LOCK_NB)` with inspectable JSON metadata, wired in `upbn/acquire3.py:380-392`), dead-holder reclamation tested in `tests/test_run_lock.py:24-33`.

3. **Fault-injection tests through trainer's save and resume checks, no vacuous assertions, mid-write disk-full, orphan-index retry, F10 power-loss states — CLOSED**
   - All publication tests run through `upbn/checkpoint_save.py:76-112` (`save_checkpoint`) and verify via `rc.open_verified_checkpoint`, `rc.checkpoint_index_problems`, and `rc.checkpoint_leftovers` (`tests/test_checkpoint_publication.py:33-98`).
   - Exact `match=` exception checks (`lines 133, 389`), exact `expected_leftovers` sets with `st_size > 0` and refusal of every leftover (`lines 51-86`), multi-chunk `HASH_PAYLOAD` for F5 (`lines 19, 298-300`), complete-pair retry refusal (`lines 137-140, 155-158`), F11 telemetry truncation and next-step save (`lines 347-372`), mid-write `ENOSPC` (`bytes_before > 0`, `lines 379-393`), orphan-index retry (`lines 396-404`), and F10 states (`lines 324-344`).

4. **Numerical-identity helper — CLOSED**
   - `upbn/numerical_identity.py:17,58-93` excludes `memoryview`/`range` from `_sequence`, returns early on shape mismatch, keys mappings by `(type(key), key)`, and rejects sequence container-type and scalar-type mismatches; covered in `tests/test_numerical_identity.py:25-65`.

5. **Symlinks — CLOSED**
   - Dangling symlink counterparts classified as leftovers and quarantined: `upbn/resume_checks.py:96-99,123-136` (`tests/test_resume_checks.py:151-169`).
   - Resume directory guard resolves `resume_path.parent.resolve()` rather than the symlink target: `upbn/checkpoint_save.py:57-67` (`tests/test_resume_checks.py:203-219`).
   - Lock refuses symlinks without touching targets via `is_symlink()`, `O_NOFOLLOW`/`ELOOP`, and `S_ISREG`: `upbn/run_lock.py:52-64` (`tests/test_run_lock.py:36-42`).

6. **Strict file-name patterns — CLOSED**
   - `\A`/`\Z` anchors and ASCII `[0-9]+` in `upbn/resume_checks.py:75-78`; `fullmatch` and actual filename reporting in `upbn/resume_checks.py:193,213,224-230`; tested in `tests/test_resume_checks.py:188-200`.

---

### New BLOCKER-level defects introduced by this delta

None.

- **Run lock audit (`upbn/run_lock.py`)**:
  - *PID reuse / start-time check / lock left by a crash*: kernel `flock` is the authority (`line 66`), not the JSON payload. On process exit, `SIGKILL`, or reboot, the kernel releases the lock, so a restarted run reclaims `.acquire3.lock` automatically regardless of PID reuse (`start_time` is wall-clock diagnostic text only and never gates acquisition).
  - *Lock acquisition racing*: `.acquire3.lock` is never unlinked in `release()` (`lines 100-104`), eliminating the unlink/recreate inode TOCTOU race; concurrent acquirers contend on the same inode via `flock(LOCK_EX | LOCK_NB)`. (A contention reader racing with `truncate()`/`json.dump()` at `lines 92-96` still fails closed.)
  - *Unreadable / malformed / non-regular lock file*: mode `0o000`/unwritable fails closed on `os.open(..., O_RDWR)` (`line 56`); non-regular files and symlinks fail closed (`lines 54-63`); corrupt/non-UTF-8 JSON is caught (`UnicodeDecodeError` is a `ValueError`, `line 31`) and either overwritten once `flock` is won or reported as `unknown` while refusing entry.
  - *Lock held across a resume by the keeper restarting the same run*: `os.open` sets `O_CLOEXEC`, so `exec` does not leak the fd; normal/exception exits release it in `upbn/acquire3.py:391-392`. (Note: if anything in the trainer process ever calls `fork()` without `exec()` while holding the lock and an orphaned child survives a parent kill, that child would inherit the `flock` open file description and block the restart; also `acquire()` `lines 91-97` do not close `handle` on write/fsync `OSError`, though CLI process exit immediately closes it.)
  - *Two hosts on a shared filesystem*: if the filesystem rejects `flock` (`ENOLCK`/`ENOSYS`/`EOPNOTSUPP`), `lines 78-80` fail closed; if the filesystem propagates `flock` across hosts, exclusion holds (only the error diagnostic's local `_process_is_alive(pid)` lacks a hostname); if the filesystem silently treats `flock` as host-local, `flock` cannot enforce cross-host exclusion (see runtime list below).
- **Trainer save seam (`upbn/acquire3.py`, `upbn/checkpoint_save.py`)**:
  - `save(step_now)` (`upbn/acquire3.py:744-785`) unconditionally calls `save_checkpoint` (`upbn/checkpoint_save.py:76-112`), which unconditionally calls `publish_checkpoint` (`line 103`), and `acquire3.py` no longer imports `publish_checkpoint` directly. No bypass exists in the delta. (Caveat: only changed hunks of `upbn/acquire3.py` are in this diff, and `tests/test_acquire3_contract.py` does not assert that `acquire3.py` has no other `torch.save` call outside `save()`.)

---

### Verdict

**READY FOR WORKER VALIDATION**

---

### What only a runtime test on the real filesystem can establish

1. **Real `torch.save` through `_HookedBinaryWriter` + `open("wb", buffering=0)`**: verify PyTorch's zipfile writer succeeds with no API mismatch, acceptable throughput on real checkpoint sizes (unbuffered raw writes), and numerical identity (`assert_numerically_identical`) on reload across a real GPU/CPU training step.
2. **Cross-host `flock` semantics on the actual storage mount**: if training directories live on NFS/Lustre/GPFS/shared storage, empirically verify two processes on two different hosts cannot both acquire `.acquire3.lock` (confirming `flock` is not host-local on that mount).
3. **Real crash/kill + keeper restart**: kill a running trainer with `SIGKILL` (including mid-save) and confirm no child/worker process retains `.acquire3.lock` and that the keeper's immediate `--resume` acquires the lock, validates the previous checkpoint, truncates logs, and completes the next save.
4. **Real power-loss / filesystem durability ordering**: unit tests mock/observe `os.fsync` calls, but only the real storage stack (filesystem mount options, write-back cache, barrier/flush behaviour) determines whether directory and file `fsync` actually persist renames and data blocks across a hard power cut.
5. **Non-resumed run invariance**: end-to-end training run comparing RNG consumption, batch order, and tensor values against baseline with `host_snapshot` + `save_checkpoint` enabled.
