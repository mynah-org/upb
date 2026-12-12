### Verdict

**NO-GO** for `--execute` on the current code. There are multiple **BLOCKER** bugs in both `family_manifest.py` and `lifecycle.py` that can silently classify real published/best/evaluated/parent/live-queued checkpoints as `REMOVE`, bypass `protected` globs, or lose all deletion tombstones mid-run.

**Conditional GO after BLOCKERs are fixed:** I would allow a first `--execute` on group manifests **only after BLOCKERs #1–#5 and #9–#12 are fixed**, covered by regression tests, and paired with:
1. regenerating the manifests and manually auditing the remaining `records_treated_as_inventories` and oversized-file lists;
2. verifying that every entry in `config/storage_milestones.json` matched at least one file; and
3. approving directly from `prune-manifest` (dry-run) output rather than the ad-hoc group script.

(`make_snapshot.py` BLOCKERs #17–#18 block any snapshot-and-delete workflow, but do **not** block a pure `prune-manifest` run that does not create or rely on snapshots.)

---

### Numbered Findings

#### A. `tools/storage/family_manifest.py`

1. **[BLOCKER] Unanchored `CKPT`/`OPTIM` regexes + wrong branch order classify `best_checkpoint_<step>.pt`, `ema_checkpoint_<step>.pt`, and multi-run directories as `REMOVE:intermediate`**
   - **Location:** `tools/storage/family_manifest.py` — `CKPT`, `OPTIM`, and `decide()`.
   - **Defect:** `CKPT = re.compile(r"checkpoint_(\d+)\.pt$")` and `OPTIM = re.compile(r"optim_(\d+)\.pt$")` are matched with `.search()`, not `^...$` / `fullmatch()`. In `decide()`, `elif c:` and `elif o:` run **before** `elif n.startswith("best"):` and `elif n.startswith(("inference_", "model")):`.
   - **Failing scenarios:**
     - A run saves `best_checkpoint_00007000.pt`, `ema_checkpoint_00007000.pt`, or `model_checkpoint_00007000.pt` while training continues to `checkpoint_00015000.pt`. `CKPT.search(n)` matches `checkpoint_00007000.pt`, `7000 != 15000`, so the best/EMA/exported file is marked **`REMOVE:intermediate`** and never reaches `n.startswith("best")`.
     - A shared directory holds checkpoints from multiple runs (`runA_checkpoint_00005000.pt`, `runB_checkpoint_00010000.pt`). `by_dir` merges them into one "run" with `last = 10000`, marking `runA`'s final checkpoint **`REMOVE:intermediate`**. Even without prefixes, a shorter restarted run writing `checkpoint_00002000.pt` into a directory that still holds an old `checkpoint_00005000.pt` has its newest checkpoint marked `REMOVE:intermediate`.

2. **[BLOCKER] Symlinked checkpoints (`best_checkpoint.pt -> checkpoint_00007000.pt`, `milestones/*.pt -> ...`) are invisible, leaving their targets marked `REMOVE:intermediate`**
   - **Location:** `tools/storage/family_manifest.py` — `weights_under()` (`if os.path.islink(p) or st.st_size < min_bytes: continue`).
   - **Defect:** Symlinks are skipped without calling `os.path.realpath(p)` to mark their targets as referenced/protected. Symlinks do not increment `st_nlink` (still `1`), and `.pt` symlinks are not scanned by `references()`.
   - **Failing scenario:** A trainer maintains `s4/run/best_checkpoint.pt -> checkpoint_00007000.pt` (or a milestone directory symlinks to a run checkpoint), and training continues to step `15000`. `checkpoint_00007000.pt` has `links == 1`, no text reference, and `7000 != 15000` -> marked **`REMOVE:intermediate`**. `--execute` unlinks it and leaves `best_checkpoint.pt` dangling.

3. **[BLOCKER] `OWN_LINE` drops real cross-run dependencies (`resumed from`) and nukes entire single-line JSON/JSONL/prose records**
   - **Location:** `tools/storage/family_manifest.py` — `OWN_LINE` and `references()` (`if "." not in line or OWN_LINE.search(line): continue`).
   - **Defect:** `OWN_LINE` applies across **all** file types (`.json`, `.jsonl`, `.md`, `.sh`, `.yaml`, `.log`) and skips the entire line whenever `\bsaved\b`, `\bnew best\b`, `\bresumed from\b`, `no optimizer state`, `\bwrote\b`, or `\bwriting\b` appears anywhere on it.
   - **Failing scenarios:**
     - Child run `s5` logs `[INFO] resumed from ../s4/run/checkpoint_00007000.pt` in `s5/train.log`. `OWN_LINE` discards it, so `s4`'s parent checkpoint is marked **`REMOVE:intermediate`**.
     - A minified JSON queue, JSONL evaluation ledger, or snapshot index contains `"note": "saved raw+ema eval"` or `"resume": "refused by design: no optimizer state"` on the same line as checkpoint paths. Every checkpoint on that line (or the entire minified file) is dropped.
     - A training record `.md` sentence says `"Published model was saved from recipe_eu/s4/run/checkpoint_00007000.pt"` -> dropped.

4. **[BLOCKER] `INVENTORY_AT = 60` and silent `max_bytes = 8 MiB` cutoff drop real dependency files (queues, eval ledgers, sweep scripts)**
   - **Location:** `tools/storage/family_manifest.py` — `INVENTORY_AT`, `references()`, `main()`.
   - **Defect:** Any file mentioning `> 60` distinct weight paths is discarded into `records_treated_as_inventories` (not even printed by `main()`). Any text file `> 8 MiB` is silently skipped with no record at all.
   - **Failing scenario:** An evaluation queue JSON with 91 entries, `EVIDENCE.json`, an evaluation summary `.jsonl`/`.tsv` covering a campaign's evaluated checkpoints, or a 10 MiB training/orchestrator log lists intermediate checkpoints that were evaluated or queued. Every checkpoint whose only citation is in that file loses `KEEP:referenced` and becomes **`REMOVE:intermediate`**.

5. **[BLOCKER] Reference matching misses symlinked absolute paths, different mount/home prefixes, `${VAR}/...` templates, `run/checkpoint_...` relative paths, `s4@7000` shorthand, and records inside `run/` subdirectories**
   - **Location:** `tools/storage/family_manifest.py` — `NAME`, `references()`, `tail_key()`, `decide()`.
   - **Defects & failing scenarios:**
     - **Symlinked absolute paths / `~`:** `references()` runs `os.path.normpath(os.path.expanduser(m))` without `os.path.realpath(m)`, and `decide()` excludes all `os.path.isabs(m)` entries from `by_tail`. If `~/disk` symlinks to `/mnt/nvme/disk`, `--family mix=/mnt/nvme/disk/mix` gives `f["path"] == realpath(f["path"]) == "/mnt/nvme/disk/..."`, while a script referencing `~/disk/mix/r1/checkpoint_00001000.pt` stores `"/home/u/disk/mix/..."`. Exact lookup, `realpath` lookup, and `by_tail` all **miss** -> `REMOVE:intermediate`.
     - **Different mount/user prefix or `${VAR}/...`:** A record from the peer DGX (`/home/other/...`), container (`/workspace/...`), or shell/Python template `"${ROOT}/s4/run/checkpoint_00007000.pt"` / `f"{base}/s4/run/checkpoint_00007000.pt"` makes `NAME` extract `"/s4/run/checkpoint_00007000.pt"` (starts with `/` because `}` is outside `NAME`'s character class). `os.path.isabs(m)` is `True` -> excluded from `by_tail` -> **misses**!
     - **Run+step notation / bare names:** Shorthand like `s4@7000`, `euB@1000` (literally used in `config/storage_milestones.json`), `--run-dir .../s4/run --step 7000`, `checkpoint_${STEP}.pt`, or bare `checkpoint_00007000.pt` in `trainer_state.json` never matches `NAME` / `"/" in m`.
     - **Generic 2-component relative paths:** A script doing `cd .../s4 && python eval.py run/checkpoint_00007000.pt` produces `m = "run/checkpoint_00007000.pt"`. `join(d, m)` resolves against the script's directory (wrong), and `tail_key(m)` returns `None` because `"run"` is in `GENERIC` and `len(parts) < 3` -> **misses**.
     - **Records inside the run directory (`r.startswith(d + os.sep)`):** `decide()` drops all records in `d` or any subdirectory of `d`. Evaluation reports stored under `s4/run/eval_7000/metrics.json`, `s4/run/README.md`, or a nested child run `s4/run/ft_v2/config.yaml` referencing `../checkpoint_00007000.pt` are ignored -> `REMOVE:intermediate`.
     - **Directory names containing `=` / `@` / `:`:** `NAME` stops at `=`, truncating `exp_lr=1e-4/run/checkpoint_00001000.pt` to `1e-4/run/checkpoint_00001000.pt`, whose `tail_key` no longer matches the real path's `tail_key`.

6. **[MAJOR] Unmatched `--milestones` fail silently; non-last valuable checkpoints and broken hardlinks have no fallback**
   - **Location:** `tools/storage/family_manifest.py` — `decide()`, `main()`; `config/storage_milestones.json`.
   - **Defect:** `decide()` checks `f["path"].endswith("/" + m)` without verifying that every milestone in `--milestones` matched at least one file. A path mismatch or typo silently protects nothing. Likewise, `storage_milestones.json` assumes Mixed21/Mixed23 milestones are protected via hardlinks (`links > 1`), which silently breaks if any copy, cross-FS move, or `rsync` without `-H` reduced `st_nlink` to `1`. Any run that overfit/diverged after an intermediate step (not in the 18-entry milestone list) loses that step unless caught by external refs.

7. **[MAJOR] Missing reference scope: symlinked dirs under `--refs`, non-`TEXT_EXT` files, `SKIP_DIRS`, and external/peer records**
   - **Location:** `tools/storage/family_manifest.py` — `TEXT_EXT`, `SKIP_DIRS`, `references()`.
   - **Defect:** `references()` skips symlinked subdirectories under `--refs`, skips `"snapshots"` (where snapshot indices may live), skips extensionless scripts and `.ipynb`/`.slurm`/`.sqlite`/`.pt` (checkpoints storing parent paths inside their own payload), and obviously cannot see references living only on the peer DGX, the dev repo, or directories omitted from `--refs`.

8. **[MINOR] `--min-mb` (default 20 MB) can shift `run_last_step`; `names_of_inode` is dead code**
   - **Location:** `tools/storage/family_manifest.py` — `weights_under()`, `decide()`.
   - **Defect:** If a run's last checkpoint is `< 20 MB` (e.g., an adapter/small encoder, or a snapshot replacing a full checkpoint) while earlier checkpoints or `optim_<last>.pt` are `>= 20 MB`, `weights_under()` omits the last checkpoint, shifting `last` backward and misclassifying `optim_<real_last>.pt` as `optimizer_intermediate`. Separately, `names_of_inode` in `decide()` is computed and never used.

---

#### B. `tools/storage/lifecycle.py` (`prune_manifest`) & Ad-Hoc Group Script

9. **[BLOCKER] `protected` glob matching breaks on symlinked paths under `~/` and on `$HOME` differences**
   - **Location:** `tools/storage/lifecycle.py` — `match()`, `prune_manifest()`; `config/storage_policy.json`.
   - **Defect:** `match()` evaluates `fnmatchcase(path, os.path.expanduser(g))` against `p` and `realpath(p)`, but **never resolves symlinks in `os.path.expanduser(g)`** and expands `~` using the **current process's `$HOME`**.
   - **Failing scenarios:**
     - `~/disk` is a symlink to `/mnt/nvme/disk`. The manifest scans `/mnt/nvme/disk/...` (so both `p` and `realpath(p)` start with `/mnt/nvme/disk/`). Policy has `"~/disk/ft-audio/*"`, which expands to `"/home/u/disk/ft-audio/*"`. Neither `p` nor `realpath(p)` matches -> **protected path check returns `False` and deletes protected files**.
     - Running `prune-manifest` under `sudo` or a different `$HOME` expands `~/` to `/root/...`, disabling **12 of the 15 protected globs** in `config/storage_policy.json`.

10. **[BLOCKER] Live-queue check misses non-canonical paths, fails OPEN on dict-wrapped queue JSON, and goes stale across a long run**
    - **Location:** `tools/storage/lifecycle.py` — `live_text()`, `prune_manifest()`.
    - **Defects & failing scenarios:**
      - **Path representation mismatch:** `p in live or os.path.realpath(p) in live` only catches literal expanded absolute paths. A `PENDING`/`RUNNING`/`HELD` queue entry referencing `~/fable-upb-staging/.../checkpoint_00005000.pt`, `$STAGE/.../checkpoint_00005000.pt`, a relative path, or `--run-dir ... --step 5000` is **missed** and deleted.
      - **Dict-wrapped JSON fails open:** `for e in json.load(open(q))` iterates dict keys (strings) if a queue file is `{"schema": ..., "entries": [...]}`. None satisfies `isinstance(e, dict)`, so `live_text()` returns `""` (not `None`) — **silently failing open**.
      - **Stale snapshot:** `live = live_text(queue_files)` runs once at startup. Hashing ~500 GiB across 400 files takes 5–20 minutes; any job queued during that window is invisible to `prune_manifest`.

11. **[BLOCKER] Mid-run crash or `OSError` loses all tombstone SHA-256 hashes and deletion logs**
    - **Location:** `tools/storage/lifecycle.py` — `prune_manifest()`, `sha256_file()`, CLI `prune-manifest` handler.
    - **Defect:** `OUT.json` is written only after `prune_manifest()` finishes the entire 400-file loop, and `hasher(p)`, `os.posix_fadvise(...)`, post-hash `os.stat(p)`, and `os.unlink(p)` are all unguarded by `try/except OSError`.
    - **Failing scenario:** After deleting 250 files (300 GiB), file #251 disappears during hashing (`FileNotFoundError`), sits in a read-only dir (`PermissionError`), hits an `OSError` in `posix_fadvise`, or the SSH session drops (`SIGHUP`). The process aborts with **zero report written**: the sha256 tombstones and list of 250 deleted files are permanently lost.

12. **[BLOCKER] Post-hash TOCTOU window omits `st_nlink`, `is_open()`, anchor, `st_dev`, and symlink-safe unlink; `open_files()` silently drops fds/PIDs**
    - **Location:** `tools/storage/lifecycle.py` — `open_files()`, `prune_manifest()`.
    - **Defects & failing scenarios:**
      - **Post-hash checks:** During multi-second `hasher(p)`, a process can open `p` for reading (no change to `st_size`/`st_ino`/`st_mtime_ns`), someone can hardlink `p` into `milestones/` (no change to `st_size`/`st_ino`/`st_mtime_ns`), or the run's anchor checkpoint can be deleted/replaced. `st2` checks none of `st_nlink == 1`, `is_open()`, `a_st`, or `st_dev`.
      - **Symlinked directory swap:** `open(p, "rb")` in `sha256_file` and `os.unlink(p)` follow symlinks in parent components (no `dir_fd` / `O_NOFOLLOW` / `fstat` verification).
      - **`open_files()` bug:** `try: for fd in os.listdir(...): st = os.stat(...) except OSError: continue` puts `try` **outside** the `for fd` loop. A single fd closing between `listdir` and `stat` (routine in active processes) aborts scanning **all remaining fds** of that PID, missing open checkpoints. `PermissionError` on other users' PIDs is also silently swallowed rather than failing closed or warning.

13. **[MAJOR] `_last_name()` uses unanchored `re.search()`, `anchors` omits `"best"`, and anchor lookup is O(N²)**
    - **Location:** `tools/storage/lifecycle.py` — `prune_manifest()`, `_last_name()`.
    - **Defect:** `_last_name()` uses `re.search(r"checkpoint_(\d+)\.pt$", f["path"])`. If a run has `checkpoint_00015000.pt` and `ema_checkpoint_00015000.pt` (or `best_checkpoint_00015000.pt`), `_last_name()` returns whichever is last in `files`. If that file's reason is `"best"`, it is excluded from `("last", "milestone", "hardlinked", "referenced")`, breaking anchor lookup. Also `_last_name()` rescans all `fam["files"]` for every file (O(N²)). (Note: when a run's last checkpoint is absent or marked `REMOVE`, `anchors.get(run)` is `None`, which does fail closed.)

14. **[MAJOR] Weak authorisation guardrails and 1-second mtime comparison**
    - **Location:** `tools/storage/lifecycle.py` — `prune_manifest()`.
    - **Defect:** While `manifest_sha256` stops post-approval manifest edits, `auth` has no `expected_files` / `max_bytes` sanity bound, no host/machine ID, and no policy hash or schema version check (`upb-family-manifest/2`, `upb-storage-policy/1`). Additionally, `int(st.st_mtime) != f["mtime"]` truncates nanoseconds (so a same-second, same-size in-place modification slips past pre-hash validation).

15. **[MAJOR] Ad-hoc group computation script fails open on queue errors and disagrees with `prune_manifest`**
    - **Location:** Ad-hoc script (`how the groups were computed from the manifests`).
    - **Defect:** `except Exception: pass` silently ignores unreadable/corrupt queue files; it hardcodes one queue directory glob (silently returning `""` if unmatched); it skips `realpath` for `prot` and `live`; it does `g.replace("~", home)` on all `~`; it skips `anchors`; and it merges `family_manifest` + `r9_manifest` into one `kept_inodes` set whereas `prune_manifest` runs per manifest. What the owner approves from `groups.json` / `group_*.tsv` can therefore differ from what `prune_manifest` actually deletes.

16. **[MINOR] Minor reporting and API edge cases**
    - **Location:** `tools/storage/lifecycle.py` — `prune_manifest()`, `live_text()`, `open_files()`.
    - **Defect:** Overlapping family roots in `auth["families"]` double-count `would_free_bytes` in dry-run. `prune_manifest(..., queue_files=[])` fails open via the Python API (empty list returns `""`). `open_files()` only checks `/proc/<pid>/fd` and misses `mmap`ped weights whose fd was closed.

---

#### C. `tools/storage/make_snapshot.py`

17. **[BLOCKER for snapshot use] `group_digest()` crashes on `bfloat16`/`float8`/quantized tensors and non-tensor entries in `model`/`ema`/`cpe`**
    - **Location:** `tools/storage/make_snapshot.py` — `group_digest()`.
    - **Defect:** The branch `t.numpy().tobytes() if t.dtype.is_floating_point or not t.dtype.is_complex else t.view_as_real().numpy().tobytes()` is a tautology (`is_floating_point` implies `not is_complex`), so `torch.bfloat16` (and `float8_*`, quantized dtypes) calls `t.numpy()` and crashes with `TypeError: Got unsupported ScalarType BFloat16`. Any non-tensor entry inside `model`/`ema`/`cpe` (e.g., `_metadata`, nested `ema = {"shadow": ..., "decay": 0.999}`) crashes on `.detach()`.
    - **Fix direction:** Hash raw bytes via `t.view_as_real()` (if complex) then `.reshape(-1).view(torch.uint8).numpy().tobytes()`, and recursively handle nested dicts/scalars or reject unexpected structures explicitly.

18. **[BLOCKER for snapshot use] `_same()` crashes on NumPy RNG state, fails closed on `NaN`, and `verify()` fails if source had no `"optimizer"` key**
    - **Location:** `tools/storage/make_snapshot.py` — `_same()`, `make()`, `verify()`.
    - **Failing scenarios:**
      - Any checkpoint saving `numpy.random.get_state()` contains a `numpy.ndarray`. `_same()` falls through to `type(a) is type(b) and a == b` -> `ValueError: The truth value of an array with more than one element is ambiguous`.
      - Any `NaN` in a non-group float or tensor causes `torch.equal` / `==` to return `False`, failing `make()`/`verify()` on a bit-identical snapshot.
      - If `src` has no `"optimizer"` key, `make()` sets `snap["optimizer"] = None` and returns `0`, but `verify()` checks `set(b) == set(a) | {"snapshot"}` and returns **`4` (proof failed)**! (`make()` should refuse sources that have no optimizer state to drop.)

19. **[MAJOR] Proof passes while shared storage (weight tying), tensor metadata, or container types differ; `group_digest()` lacks field delimiters**
    - **Location:** `tools/storage/make_snapshot.py` — `group_digest()`, `_same()`, `verify()`.
    - **Defects:**
      - `group_digest()` calls `.detach().cpu().contiguous()` and hashes per-tensor values independently. If tied weights (`embed.weight` and `lm_head.weight`) become untied copies, or `nn.Parameter` becomes `torch.Tensor`, or `requires_grad`/strides differ, `verify()` still returns `0`.
      - `_same()` treats `list` and `tuple` as interchangeable (`isinstance(..., (list, tuple))` without `type(a) is type(b)`), ignores `OrderedDict` vs `dict` and key order, and treats `-0.0 == +0.0` in non-group tensors.
      - `group_digest()` concatenates `k`, `str(t.dtype)`, `str(tuple(t.shape))`, and raw bytes without length prefixes or delimiters (poor canonicalization hygiene for a proof digest).
      - `verify()` does not check that `model`/`cpe` are non-empty or check the sidecar `.json` index.

20. **[MAJOR] Unified-memory OOM hazard, source-swap race, and `out` clobber race**
    - **Location:** `tools/storage/make_snapshot.py` — `sha256_file()`, `make()`, `verify()`.
    - **Defects:**
      - `sha256_file()` omits `posix_fadvise(POSIX_FADV_DONTNEED)` (unlike `lifecycle.py` — the exact issue that killed a GPU job on 2026-12-11), `make()` keeps both `ck` and `back` loaded in RAM simultaneously, and `verify()` computes `sha256_file(src)` twice.
      - Source race check checks `(st_size, st_mtime_ns)` but not `(st_dev, st_ino)`, and hashes `src` *before* `load(src)` rather than verifying `src` didn't change between hashing and loading.
      - `make()` does not modify `src`, **but** `os.path.exists(out)` + later `os.replace(out + ".tmp", out)` can clobber `out` if a concurrent process creates `out` in between (or silently replaces a broken symlink at `out`).

---

#### D. Gaps in the Destructive Tests (`tests/test_prune_manifest.py` & `tests/test_family_manifest.py`)

21. **[MAJOR] Weakened assertion + critical untested failure modes**
    - **Broken assertion in `test_prune_manifest.py`:** `assert target.exists() or case == "changed"` — in `case == "changed"`, the test **does not even assert that `target` survived**!
    - **Untested dangerous behaviours in `test_prune_manifest.py`:**
      1. In-place modification with **same size** (mtime-only / subsecond mtime) or inode swap with same size.
      2. **All post-hash TOCTOU paths:** file modified during hashing (`changed while it was hashed` is untested!), file opened during hashing, file hardlinked during hashing, anchor deleted during hashing, file vanished during hashing.
      3. **All symlink cases:** target replaced by symlink (`not a regular file`), parent dir symlink pointing outside root (`outside the family's root`), `~/` protected glob vs symlinked realpath, `$HOME` mismatch, and symlinked `best_checkpoint.pt -> checkpoint_*.pt` end-to-end.
      4. **Realistic live queue cases:** queue entries with `~`, `$STAGE`, relative paths, or dir+step; dict-wrapped queue JSON; `RUNNING`/`HELD` statuses; multiple queue files where one fails; empty `queue_files=[]`; queue modified mid-prune.
      5. **Real `open_files()`** (all tests mock `is_open`), including transient fd close inside a PID and `PermissionError` on another PID.
      6. **CLI `prune-manifest` entrypoint** (`--execute` parsing, existing `OUT.json` refusal, `POLICY.json` loading) and **mid-run crash/OSError durability** (tombstone preservation).
      7. **`anchors` edge cases:** last checkpoint kept via `milestone`/`hardlinked`/`referenced`/`best`, sibling `ema_checkpoint_<last>.pt` colliding with `_last_name()`, overlapping families in `auth["families"]`, and directories with `run_last_step is None`.
    - **Untested in `test_family_manifest.py` / missing entirely:** cross-run `resumed from` and single-line JSON with `OWN_LINE` words; `> 60`-entry real queue file; `best_checkpoint_<step>.pt` / `ema_checkpoint_<step>.pt`; multi-run shared directories; unmatched milestones; `${VAR}/...` and symlinked absolute references; and **zero tests** for `make_snapshot.py`.

---

#### E. Fix Before First Real `--execute` vs. Can Wait

##### Must fix BEFORE the first `--execute` (500 GiB / ~400 files)
1. **Fix `family_manifest.py` BLOCKERs (#1–#5) + unmatched milestone check (#6):**
   - Anchor `CKPT` and `OPTIM` (`^checkpoint_(\d+)\.pt$`, `^optim_(\d+)\.pt$`), and put `best`/`export` checks ahead of `REMOVE` rules (or rely on anchored regexes so prefixed names fall to `KEEP`).
   - Resolve symlinked weight files (e.g., `best_checkpoint.pt -> ...` and symlinks under `--refs`/milestone dirs) and protect their `realpath` targets.
   - Replace the blanket `OWN_LINE` filter: never drop `resumed from` for *other* runs; restrict trainer-own-write suppression to log files (`.log`/`.out`/`.txt`) whose path matches the same run or parent of `run/`, never `.json`/`.jsonl`/`.md`/`.sh`/`.yaml`.
   - Do **not** blindly discard `> 60`-entry files (especially queue/eval JSON/JSONL/TSV/CSV files) — only classify explicit manifest/inventory schemas (`upb-family-manifest/*`, `storage_audit*`), print any excluded inventory or `> max_bytes` file prominently to stderr/stdout, and review every single one before approval.
   - Normalize references with `os.path.realpath()` as well as `normpath(expanduser())`, index **all** path mentions (including absolute paths and `${VAR}/...` tails) by `tail_key` as a fallback (at least for non-generic 2–3 component tails), scan `d` subdirectories for eval/child records (excluding only the trainer's own log), and fail loudly if any entry in `--milestones` matches `0` files.
2. **Fix `lifecycle.py` BLOCKERs (#9–#12) + ditch the ad-hoc script for approval (#15):**
   - In `match()`, resolve symlinks in the static prefix of every `protected` glob (`realpath` of the non-wildcard prefix), match against both raw and `realpath` forms, and refuse to run if `~` expansion doesn't match the manifest's home prefix (or require explicit `--home` / resolved policy paths).
   - In `live_text()`, require top-level `list` (fail closed on `dict` or empty `queue_files`), expand `~` and match by `realpath` + `tail_key` (not just raw full-path substring), and **re-read queues inside the loop** (or per file before unlink).
   - Write tombstones incrementally to an append-only JSONL journal (`fsync` per entry, written *before* or immediately on each unlink) and catch per-file `OSError` in `hasher`/`stat`/`posix_fadvise`/`unlink` so a single failure never aborts without recording prior deletions.
   - Re-check `st2.st_nlink == 1`, `st2.st_dev == st.st_dev`, `is_open()`, `a_st`, and `live` **after** `hasher(p)` and right before `unlink`; open with `O_NOFOLLOW` + `fstat` check; fix `open_files()` so `try/except OSError` is **inside** the `for fd` loop and `PermissionError` is tracked/reported.
   - Add `expected_files` and `max_freed_bytes` (plus hostname) to `auth` (#14), and generate owner approval numbers from `prune-manifest` dry-run output directly — not the ad-hoc script.
   - Add regression tests for all of the above and fix `assert target.exists() or case == "changed"` (#21).

##### Can wait until AFTER today's first `--execute`
- **All `make_snapshot.py` fixes (#17–#20)** — *strictly* if today's `--execute` only deletes `intermediate` / `optimizer_intermediate` / `optimizer_last` and does **not** use `make_snapshot.py` to replace any checkpoint. (If snapshots are used today, #17, #18, and the `posix_fadvise` OOM part of #20 become immediate BLOCKERs.)
- `_last_name()` O(N²) optimization (#13 performance part; still fix the `re.search` anchoring and `"best"` anchor reason if any run's last checkpoint could be named `best_*`).
- `names_of_inode` dead-code cleanup (#8), overlapping-family dry-run deduplication (#16), `/proc/<pid>/maps` mmap detection (#16), and delimiter-hardened `group_digest()` (#19).
- Cross-machine reference federation (scanning peer DGX / dev-machine records automatically) (#7), provided the owner manually verifies today's target families are historical and have no active references from the peer machine.

*(Note on what was not verified: this review inspected only the source excerpts and tests provided in the prompt; `LIVE_STATES` in `lifecycle.py`, the actual DGX directory layouts, symlink structure, and live queue schemas on the two machines were not inspected.)*
