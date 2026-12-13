### First-Round Findings Verification

1. **False refusal when `rng_flow` is `None`** — **CLOSED**
   - `upbn/resume_checks.py` (`checkpoint_state_problems`): `if "rng_flow" not in checkpoint or (require_flow_rng and checkpoint["rng_flow"] is None):` and `elif not require_flow_rng and checkpoint["rng_flow"] is not None:`.
   - `upbn/acquire3.py` (`main`): passes `require_flow_rng=T.flow_rng_state(model) is not None`.
2. **`torch.load` before index verification** — **CLOSED**
   - `upbn/acquire3.py` (`main`): calls `RC.open_verified_checkpoint(a.out, src)` and raises on `index_problems` before `ck = torch.load(resume_file if a.resume else src, ...)`, reusing the verified open file handle `resume_file`, and then verifies `ck["step"] == resume_step`.
3. **Publish-before-hash window** — **CLOSED**
   - `upbn/checkpoint_publication.py` (`publish_checkpoint`): writes `checkpoint_tmp`, calls `_fsync_file(checkpoint_tmp)`, hashes `checkpoint_tmp` via `_hash_file`, writes and fsyncs `index_tmp` with `"full_sha256": digest`, and only then executes `os.replace(checkpoint_tmp, final)` and `os.replace(index_tmp, index)`. Wired in `upbn/acquire3.py` (`save`).
4. **Receipt hash comparison** — **CLOSED**
   - `upbn/resume_checks.py` (`open_verified_checkpoint`, `checkpoint_index_problems`, `checkpoint_index_payload`, `_is_valid_checkpoint_file`): compares `rec.get("full_sha256")` against the actual file SHA-256.
   - `upbn/acquire3.py` (`main`, `save`): records verified `resume_sha256` in `resumed_from` and records `last_checkpoint_sha256` (`publication.sha256` or `resumed_from["sha256"]`) in `results.json`.
5. **Fresh run into a used directory** — **CLOSED** (with a new symlink defect in the `--resume` branch; see Defect 5a below)
   - `upbn/acquire3.py` (`main`): `if not a.resume and a.out.exists() and any(a.out.iterdir()):` refuses a fresh run in any non-empty directory, and `if a.resume and a.out.exists() and any(a.out.iterdir()) and a.out.resolve() != a.resume.resolve().parent.resolve():` refuses resuming into another non-empty directory.
6. **Telemetry truncation** — **CLOSED**
   - `upbn/acquire3.py` (`truncate_log`, `main`): truncates `"checkpoint_save_telemetry.jsonl"` alongside `"train_telemetry.jsonl"` and `"progress.jsonl"`, handles `needs_newline`, fsyncs `.after_step_*` and `.tmp`, replaces atomically, and calls `sync_dir(path.parent)`.
7. **Foreign checkpoint at the resume step** — **CLOSED**
   - `upbn/resume_checks.py` (`_checkpoint_directory_problems`): `elif step == resume_step and p.resolve() != resume_path.resolve(): foreign_same_step.append(p.name)`.
8. **Host copy** — **CLOSED**
   - `upbn/acquire3.py` (`host_snapshot`, `save`): takes one recursive `.detach().cpu()` pass (`serialized_payload = host_snapshot(payload)`) and serializes `serialized_payload` directly.

---

### New Defects (Most Severe First)

#### 1. Power loss during retry after an orphan-file crash can leave a mismatched `(checkpoint.pt, checkpoint.json)` pair that permanently deadlocks repeated saves (Invariant Violation)
- **Files / functions / lines**:
  - `upbn/resume_checks.py`, `quarantine_incomplete_checkpoint_artifacts`:
    `source.replace(target)` (no directory `fsync` after moving orphans aside)
  - `upbn/resume_checks.py`, `incomplete_checkpoint_artifacts`:
    ```python
    if path.exists() or path.is_symlink():
        if not index.exists() and not index.is_symlink():
            candidates.append(path)
    if index.exists() or index.is_symlink():
        if not path.exists() and not path.is_symlink():
            candidates.append(index)
    ```
  - `upbn/acquire3.py`, `save`:
    `RC.quarantine_incomplete_checkpoint_artifacts(path)` followed by `problem = RC.existing_checkpoint_problem(path, step_now)` and `publish_checkpoint(...)`
- **Failing scenario**:
  1. Run 1 crashes at F9 while saving step 20, leaving durable `checkpoint_000020.pt` (bytes `B1`, hash `H1`) and no `checkpoint_000020.json` (or symmetrically, power loss at F10 persists only `checkpoint_000020.json` with `H1` and not `checkpoint_000020.pt`).
  2. Run 2 resumes from `checkpoint_000010.pt` (accepted). Because `config["resumes"]` changed (and binary identity is not guaranteed), Run 2's step-20 payload has bytes `B2` with hash `H2 != H1`.
  3. At step 20, `save(20)` calls `quarantine_incomplete_checkpoint_artifacts(path)`, which renames `checkpoint_000020.pt -> checkpoint_000020.pt.interrupted` **without fsyncing the directory**, then `publish_checkpoint` writes `B2`/`H2` to `.tmp` files and executes `os.replace(checkpoint_tmp, final)` and `os.replace(index_tmp, index)`.
  4. **Power loss occurs before `_fsync_directory(final.parent)`.** Because the directory was not fsynced after quarantine, the filesystem can persist `index_tmp -> checkpoint_000020.json` (`H2`) while not persisting the quarantine/replacement of `checkpoint_000020.pt` — leaving old `checkpoint_000020.pt` (`H1`) alongside new `checkpoint_000020.json` (`H2`) (or new `.pt` `H2` alongside old `.json` `H1` in the symmetric case).
  5. After reboot: resuming from `checkpoint_000020.pt` is refused (SHA-256 mismatch). Resuming from `checkpoint_000010.pt` is accepted (`_is_valid_checkpoint_file` is `False`). When training reaches step 20 again, `incomplete_checkpoint_artifacts` returns `[]` because **both** `.pt` and `.json` exist, and `existing_checkpoint_problem` raises `RuntimeError: refusing to reuse existing checkpoint`. Every repeated save at step 20 fails until manual repair.
- **Minimal fix**: Fsync the parent directory (`os.fsync` on the directory fd) at the end of `quarantine_incomplete_checkpoint_artifacts` whenever `moved` is non-empty (and likewise in `upbn/checkpoint_publication.py:_quarantine_stale_temporary`), so any prior orphan is durably removed from its final name before `publish_checkpoint` creates or renames new files.

#### 2. Fixed temporary filenames and unlocked quarantine misclassify and corrupt concurrent legitimate saves
- **Files / functions / lines**:
  - `upbn/checkpoint_publication.py`, `publish_checkpoint`:
    `checkpoint_tmp = final.with_name(final.name + ".tmp")`
    `index_tmp = index.with_name(index.name + ".tmp")`
  - `upbn/checkpoint_publication.py`, `_quarantine_stale_temporary` & `upbn/resume_checks.py`, `quarantine_incomplete_checkpoint_artifacts`:
    `while target.exists() or target.is_symlink(): ... os.replace(path, target)`
  - `upbn/resume_checks.py`, `checkpoint_leftovers`:
    `if _CK_TMP.match(p.name) or _IDX_TMP.match(p.name): found["temporary"].append(p)`
  - `upbn/acquire3.py`, `main`: no run-directory lock.
- **Failing scenario**:
  1. Process A is legitimately writing `checkpoint_000020.pt.tmp` (or is in the F9 window between publishing `.pt` and `.json`).
  2. `checkpoint_leftovers` classifies Process A's live `.tmp` (and transiently unindexed `.pt`) as interrupted leftovers.
  3. If Process B concurrently enters `save(20)` in the same directory, `_quarantine_stale_temporary` renames Process A's open `checkpoint_000020.pt.tmp` to `.interrupted` and creates a new `checkpoint_000020.pt.tmp`. Process A finishes writing to the unlinked/renamed inode, then calls `_fsync_file(checkpoint_tmp)` and `_hash_file(checkpoint_tmp)` on **Process B's partially written file**, records that partial hash in `index_tmp`, and then publishes Process B's later-completed `.pt` with the partial-file `.json` — producing a corrupted, mismatched checkpoint pair (which also triggers the Defect 1 deadlock).
  4. In the F9 window, Process B's `quarantine_incomplete_checkpoint_artifacts` renames Process A's just-published `checkpoint_000020.pt` and `checkpoint_000020.json.tmp` out from under Process A, crashing Process A with `FileNotFoundError`.
  5. Additionally, `while target.exists() ... os.replace(path, target)` has a TOCTOU race where two concurrent quarantines pick the same `target` and overwrite one another's preserved bytes.
- **Minimal fix**: Acquire an exclusive lockfile (e.g. `fcntl.flock` on `a.out / ".acquire3.lock"`) for the lifetime of `acquire3.py:main` so a second writer cannot enter the same run directory; and use per-attempt unique temporary filenames in `publish_checkpoint` (e.g. `f"{final.name}.tmp.{os.getpid()}.{uuid4().hex[:8]}"`) so two publishers never collide on the same `.tmp` path.

#### 3. Fault-injection suite does not exercise the wired trainer path and contains vacuous / misleading assertions
- **File / functions / lines**: `tests/test_checkpoint_publication.py` (`_assert_p1_p2`, `_assert_p3`, `_run_parent_fault`, `_run_kill_fault`, F1–F13, `test_index_without_checkpoint_is_recognised_and_does_not_block_previous_resume`).
- **Concrete gaps**:
  1. **Trainer path completely bypassed across ALL rows F1–F13**: `upbn.acquire3` is never imported or invoked. None of `acquire3.py:save`, `RC.open_verified_checkpoint` (what `acquire3.py:main` actually calls on resume; tests only call `rc.checkpoint_index_problems`), `RC.quarantine_incomplete_checkpoint_artifacts`, `RC.existing_checkpoint_problem`, `truncate_log`, `host_snapshot`, or `publish_checkpoint`'s `callable(payload)` (`torch.save`) path is ever tested.
  2. **F9 retry bypasses quarantine and refusal (`_assert_p3`, line 53)**: `_assert_p3` calls `publish_checkpoint` directly, which silently overwrites the unindexed `checkpoint_000020.pt` left by F9 without ever exercising `quarantine_incomplete_checkpoint_artifacts` or `existing_checkpoint_problem`.
  3. **F10 & F11 `_assert_p3` overwrites an already-valid checkpoint and never tests power-loss reorder or telemetry**:
     - After F10 (`after_index_publish_before_directory_fsync`) and F11 (`after_directory_fsync_before_telemetry`), both `checkpoint_000020.pt` and `.json` exist and are valid. Calling `_assert_p3` silently overwrites that valid checkpoint via `publish_checkpoint`, whereas `acquire3.py:save` would raise via `existing_checkpoint_problem`.
     - F10's `SIGKILL` test never tests power-loss directory states before `fsync(dir)` (neither rename durable, only `.pt` durable, only `.json` durable, or F9-retry power loss); `SIGKILL` keeps kernel page-cache renames intact, making F10 identical to F11.
     - F11 (`test_F11_after_publication_before_save_telemetry`) never creates, writes, or truncates `checkpoint_save_telemetry.jsonl` (or `train_telemetry.jsonl`).
  4. **Vacuous assertions in `_assert_p1_p2` (lines 42–49)**:
     - `for path in run.glob("checkpoint_000020.pt"):` executes 0 iterations in F1–F8, F13, and `test_index_without_checkpoint` (where `.pt` does not exist), and no test checks that `.tmp` / `.interrupted` files are refused by `open_verified_checkpoint` / `checkpoint_index_problems`.
     - `assert all(path != previous for values in leftovers.values() for path in values)` is vacuously `True` when `leftovers` is empty; F2–F9 and F13 never assert that the expected leftovers (partial `.pt.tmp`, `.json.tmp`, unindexed `.pt`) exist and are classified by `checkpoint_leftovers`.
  5. **Over-broad exception assertion in `_run_parent_fault` (line 76)**: `with pytest.raises((RuntimeError, OSError)):` has no `match=`, so an accidental `RuntimeError`/`OSError` thrown before the intended hook passes the test.
  6. **F13 never tests mid-write `ENOSPC` (`test_F13_disk_full_at_each_checkpoint_write`, lines 166–170)**: hooking `before_checkpoint_write_chunk` and `before_index_write_chunk` raises on chunk 0 (`bytes_before == 0`), never testing disk-full after partial bytes have been written to `.pt.tmp` or `.json.tmp`.
  7. **`test_index_without_checkpoint_is_recognised_and_does_not_block_previous_resume` (lines 180–186)**: never tests that a repeated save at step 20 quarantines the orphan `.json` and succeeds.
- **Minimal fix**: Add tests wired through `acquire3.py:save` (or the exact save/quarantine/refusal/telemetry sequence with a callable `torch.save` payload) and `RC.open_verified_checkpoint`; assert exact expected leftovers for each fault row and refuse every leftover as a resume source; pass `match=f"injected {event}"` to `pytest.raises`; trigger F13 `ENOSPC` on `bytes_before > 0` (partial write); explicitly simulate all F10 power-loss directory outcomes instead of overwriting valid F10/F11 checkpoints in `_assert_p3`; and test repeated save after orphan `.json`.

#### 4. `upbn/numerical_identity.py` reports false equality for unequal types/containers and mishandles shape mismatches
- **File / functions / lines**:
  - `upbn/numerical_identity.py`, `numerical_identity_problems`:
    - Line 79: `if left != right:`
    - Lines 60–68: `left_keys, right_keys = set(left), set(right)`
    - Lines 69–78: `if _sequence(left) or _sequence(right):` (where `_sequence` only excludes `(str, bytes, bytearray)`)
    - Lines 55–59: continues into `_exact_array_equal(left, right)` even after `tuple(left.shape) != tuple(right.shape)`.
- **Failing scenarios**:
  1. **Scalar type conflation (`bool` vs `int`, `int` vs `float`, `bytes` vs `bytearray`)**:
     - `numerical_identity_problems({"flag": True}, {"flag": 1})` returns `[]` (equal).
     - `numerical_identity_problems({"step": 1}, {"step": 1.0})` returns `[]` (equal), even though `resume_checks.py` rejects `step: 1.0` (`type(step) is not int`).
     - `numerical_identity_problems({"k": b"abc"}, {"k": bytearray(b"abc")})` returns `[]`.
  2. **Mapping key type conflation**:
     - `numerical_identity_problems({1: "a"}, {True: "a"})` and `numerical_identity_problems({1: "a"}, {1.0: "a"})` return `[]` because `set({1}) == set({True}) == set({1.0})`.
  3. **Container type conflation (`tuple` vs `list`, `memoryview`/`range` vs `list`)**:
     - `numerical_identity_problems({"rng_python": (3, (1, 2), None)}, {"rng_python": [3, [1, 2], None]})` returns `[]` (equal), even though `random.setstate` requires `tuple` (and `CHECKPOINT_SERIALIZATION` explicitly requires tuple structure for RNG state).
     - `numerical_identity_problems(memoryview(b"ab"), [97, 98])` and `numerical_identity_problems(range(2), [0, 1])` return `[]`.
  4. **Post-shape-mismatch execution**: when `left.shape != right.shape` (e.g. non-broadcastable multi-hundred-MB tensors), `visit` still calls `_exact_array_equal`, where `left == right` raises `RuntimeError` and falls back to `left.tolist() == right.tolist()`, allocating huge Python lists (and for broadcastable shapes like `(2, 1)` vs `(2, 3)` with matching values, omits `"tensor values differ"`).
  5. **Note on NaN**: `NaN` vs non-`NaN` never falsely reports equality (`left == right` is `False`, `nan != x` is `True`). Note that `NaN` vs `NaN` also reports unequal (fails reflexivity if an identical state ever contains `NaN`, though `finite_state_problem` guards model/EMA tensors).
- **Minimal fix**:
  - In `visit`'s array branch, `return` after recording dtype/shape mismatches when `tuple(left.shape) != tuple(right.shape)` (avoiding `_exact_array_equal` on mismatched shapes).
  - Reject mismatched scalar types (`bool` vs `int`/`float`, `int` vs `float`, `bytes` vs `bytearray`), reject `tuple` vs `list` (and exclude `memoryview`/`range` from `_sequence`), and compare mapping keys by `(type(k), k)` or distinguish `bool`/`int`/`float` keys.

#### 5. Symlink handling bugs in `--resume` directory guard and leftover classification/quarantine
- **5a — `upbn/acquire3.py`, `main`**:
  ```python
  if a.resume and a.out.exists() and any(a.out.iterdir()) and a.out.resolve() != a.resume.resolve().parent.resolve():
      raise SystemExit("--resume: a non-empty output directory must be the checkpoint's own run directory")
  ```
  - **Failing scenarios**:
    1. *False refusal*: `a.out/checkpoint_000010.pt` is a symlink to `/archive/checkpoint_000010.pt` (with `a.out/checkpoint_000010.json` beside it). `a.resume.resolve().parent.resolve()` resolves to `/archive != a.out.resolve()`, refusing a valid resume in `a.out`.
    2. *Bypass with mismatched index*: `/runs/run2/checkpoint_000010.pt` is a symlink pointing to `/runs/run1/checkpoint_000010.pt`, with `/runs/run2/checkpoint_000010.json` beside it. Passing `--out /runs/run1 --resume /runs/run2/checkpoint_000010.pt` passes line 414 (`a.resume.resolve().parent.resolve() == /runs/run1`), while `_read_checkpoint_index` reads `/runs/run2/checkpoint_000010.json` from the foreign directory.
  - **Minimal fix**: Check `a.out.resolve() != a.resume.parent.resolve()` (resolve the directory containing `a.resume`, not the symlink target of the checkpoint file).

- **5b — `upbn/resume_checks.py`, `checkpoint_leftovers` & `incomplete_checkpoint_artifacts`**:
  ```python
  elif _CK.match(p.name) and not (p.with_suffix(".json").exists() or p.with_suffix(".json").is_symlink()):
  elif _IDX.match(p.name) and not (p.with_suffix(".pt").exists() or p.with_suffix(".pt").is_symlink()):
  ```
  and in `incomplete_checkpoint_artifacts`:
  ```python
  if path.exists() or path.is_symlink():
      if not index.exists() and not index.is_symlink():
          candidates.append(path)
  if index.exists() or index.is_symlink():
      if not path.exists() and not path.is_symlink():
          candidates.append(index)
  ```
  - **Failing scenario**: If `checkpoint_000020.pt` exists and `checkpoint_000020.json` is a **dangling symlink** (or vice versa), `.is_symlink()` is `True`, so `checkpoint_leftovers` fails to classify the orphan, and `incomplete_checkpoint_artifacts` returns `[]` — causing `existing_checkpoint_problem` to refuse `save(20)` while `_is_valid_checkpoint_file` ignores it on resume.
  - **Minimal fix**: In `checkpoint_leftovers`, test `not p.with_suffix(".json").is_file()` / `not p.with_suffix(".pt").is_file()`. In `incomplete_checkpoint_artifacts`, treat a dangling symlink (`p.is_symlink() and not p.exists()`) as missing its target and include the dangling symlink itself in `candidates` for quarantine.

#### 6. Filename regex accepts trailing newline and non-ASCII digits; misleading filename in `later` error for multi-digit names
- **File / functions / lines**:
  - `upbn/resume_checks.py`, module regexes:
    ```python
    _CK = re.compile(r"^checkpoint_(\d+)\.pt$")
    _CK_TMP = re.compile(r"^checkpoint_(\d+)\.pt\.tmp$")
    _IDX = re.compile(r"^checkpoint_(\d+)\.json$")
    _IDX_TMP = re.compile(r"^checkpoint_(\d+)\.json\.tmp$")
    ```
  - `upbn/resume_checks.py`, `_checkpoint_directory_problems`:
    `f"--resume: {out_dir} already holds checkpoint_{max(later):06d}.pt beyond resume step {resume_step}; ..."`
- **Failing scenarios**:
  1. In Python `re`, `$` matches before a trailing `\n`. `_CK.match("checkpoint_000020.pt\n")` (used in `checkpoint_leftovers`, `_is_valid_checkpoint_file`, `_checkpoint_directory_problems`) matches, inconsistent with `_CK.fullmatch` in `_read_checkpoint_index`.
  2. Without `re.ASCII`, `\d+` matches non-ASCII Unicode digits (e.g. `checkpoint_٠٠٠٠٢٠.pt`), which `int(...)` parses as `20` and `_is_valid_checkpoint_file` / `open_verified_checkpoint` treat as a published checkpoint.
  3. If `out_dir` holds a valid checkpoint with extra leading zeros (e.g. `checkpoint_0000020.pt`, step 20), `_checkpoint_directory_problems` refuses correctly, but its error message names the nonexistent `checkpoint_000020.pt` instead of `checkpoint_0000020.pt`. (Steps `>= 1_000_000`, e.g. `checkpoint_1000000.pt`, format and match properly.)
- **Minimal fix**: Anchor with `\A...\Z` and `[0-9]+` (e.g. `re.compile(r"\Acheckpoint_([0-9]+)\.pt\Z")`), and record `(step, p.name)` in `later` so the error message reports the actual filename.

---

### Non-Resuming Run Numerical Identity Check (Area 4)
- **No defects found** in the `upbn/acquire3.py` diff that alter RNG consumption, batch order, or tensor values of a non-resuming run: `host_snapshot` performs a read-only `.detach().cpu()` copy without touching RNG or mutating live tensors; `effective_pools_digest`, `empty_pool_problems`, `finite_state_problem`, and `nonfinite_grad_problem` are read-only; `T.flow_rng_state(model)` in `main` is guarded by `if a.resume:`; and `save(step)` executes at the same position in the loop.

---

### Verdict

**FIX FIRST**
1. Fsync the parent directory after quarantining orphans in `quarantine_incomplete_checkpoint_artifacts` (and `_quarantine_stale_temporary`) so power loss on a retry cannot produce a deadlocking mismatched `(checkpoint.pt, checkpoint.json)` pair.
2. Add a run-directory exclusive lock in `acquire3.py:main` and per-attempt unique `.tmp` filenames in `publish_checkpoint` so concurrent legitimate saves cannot be misclassified or corrupted.
3. Wire fault-injection tests through `acquire3.py:save`, `RC.open_verified_checkpoint`, `quarantine_incomplete_checkpoint_artifacts`, `existing_checkpoint_problem`, `truncate_log`, and `torch.save` (callable payload); eliminate vacuous assertions in `_assert_p1_p2`, add `match=` to `pytest.raises`, test mid-write `ENOSPC` in F13, test orphan-`.json` retry, and test F10 power-loss directory states without overwriting valid checkpoints in `_assert_p3`.
4. Fix `upbn/numerical_identity.py` to stop after shape mismatch and reject `bool`/`int`/`float`, `bytes`/`bytearray`, `tuple`/`list`, `memoryview`/`range`, and type-mismatched mapping keys.
5. Fix symlink resolution in `acquire3.py:main` (`a.resume.parent.resolve()`) and dangling-symlink handling in `checkpoint_leftovers` / `incomplete_checkpoint_artifacts`.
6. Tighten `_CK`/`_CK_TMP`/`_IDX`/`_IDX_TMP` to `\A...([0-9]+)...\Z` and report the actual filename in `_checkpoint_directory_problems`.
