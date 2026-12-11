I can see the `END OF INPUT` marker and the 12 inlined files (plus the appended `eos_replay.label_item` function).

---

### 1. `tools/storage/lifecycle.py`, `tests/test_storage_lifecycle.py`, `config/storage_policy.json`, `docs/storage.md`

**1. [BLOCKER] `tools/storage/lifecycle.py` — `propose` & `prune`: `propose` can select a `REBUILDABLE` file as the `retained` copy of a `REDUNDANT` file, and `prune` then deletes BOTH copies.**
- **Failing scenario:** `/cache/x.pt` (`REBUILDABLE`, unreferenced) and `/runs/B/x.pt` (`REDUNDANT`, unreferenced, same sha256, different inode) are the only two copies. In `propose`, `keep = [p for p in flat if by_path.get(p, {}).get("class") != "REDUNDANT"]` selects `/cache/x.pt` (because `"REBUILDABLE" != "REDUNDANT"`). `propose` emits `/runs/B/x.pt` (with `retained="/cache/x.pt"`) and `/cache/x.pt` (`REBUILDABLE`, `retained=None`). When `classified` orders `/runs/B/x.pt` before `/cache/x.pt` (arbitrary `scandir` order), `prune` (with `classes: ["REBUILDABLE", "REDUNDANT"]`) verifies `/cache/x.pt` exists with matching hash, unlinks `/runs/B/x.pt`, and next unlinks `/cache/x.pt` with no retained-copy check. Both copies are deleted. (Also, if `by_path.get(p)` is missing, `.get("class")` is `None != "REDUNDANT"`, picking an unclassified path as keeper.)
- **Minimal fix:** In `propose`, restrict keepers to non-removable classes present in `by_path`:
  `keep = [p for p in flat if by_path.get(p, {}).get("class") not in (None, *REMOVABLE)]`.
  In `prune`, collect the `(st_dev, st_ino)` (and realpaths) of every `it["retained"]` in `body["items"]` before unlinking, and skip any item whose inode/path is a retained copy of another item in the proposal.

**2. [HIGH] `tools/storage/lifecycle.py` — `main` (`prune`): `--policy` is optional and undocumented, silently disabling the `protected` re-check on CLI invocations.**
- **Failing scenario:** An operator runs `lifecycle.py prune proposal.json auth.json refs.json out.json` following the module docstring (which does not even mention `--policy`). `main()` sets `policy = {}` and passes `policy_protected = []` to `prune()`. Any file newly added to `config/storage_policy.json`'s `protected` list (or present in a hand-edited/stale proposal) bypasses `elif match(p, policy_protected)` and is deleted.
- **Minimal fix:** Make `POLICY.json` a required positional argument to `prune` (both in CLI and docstring), validate that `policy.get("protected")` is a non-empty list, and fail closed if unreadable.

**3. [HIGH] `tools/storage/lifecycle.py` — `PATH_RE`, `collect_refs`, `referenced`: dependency detection misses non-ASCII, space/colon, relative/`~`, and symlinked paths, and ignores non-listed file types / large files.**
- **Failing scenario:**
  - *Non-ASCII / punctuation*: A queue command or config references `/home/user/runs/zˤ_arm/ck.pt` (Kabyle emphatic segment name) or `/home/user/runs/2026-12-11T20:00:00/ck.pt` or `/home/user/my runs/ck.pt`. `PATH_RE` stops at `ˤ`, `:`, or space, recording `/home/user/runs/z` or `/home/user/runs/2026-12-11T20` — neither is an ancestor of the real path, so `referenced()` returns `None`.
  - *Symlinks / unnormalized paths*: A queue entry names `~/runs/A/ck.pt`, `/home/user/r9_link/A/ck.pt` (symlinked parent), or `/home/user/runs/B/../A/ck.pt`. `inventory()` stores the physical path; neither `collect_refs()` nor `referenced()` expands `~`, normalizes `..`/`//`, or resolves `os.path.realpath`, so `referenced()` returns `None`.
  - *Hidden references*: Wrapper scripts (`.sh`, `.py`) and manifests > 50 MB are skipped by `collect_refs()`, and queue entries that pass short run names (e.g., `fetch_peer_ckpt.sh R10-FLAT-XJ`) never produce a matching path.
- **Minimal fix:** Expand `PATH_RE` to allow UTF-8 non-whitespace path characters (excluding quotes/shell delimiters `"'<>;|&` and trailing punctuation), also match `~/...` and expand via `os.path.expanduser`, normalize with `os.path.normpath` and store BOTH lexical and `os.path.realpath` forms in `refs` (checking both in `referenced()`), and index `referenced` by `(st_dev, st_ino)` for existing targets. Do not silently drop files >= 50 MB — stream line-by-line instead.

**4. [HIGH] `tools/storage/lifecycle.py` — `manifest_of`, `archive`, `verify`: hardlinks break `verify()`, symlinks and empty directories are unverified, truncated streams crash or deadlock `zstd`, and failed archives are promoted to the final path.**
- **Failing scenario:**
  - *Hardlinks*: Directory `exp/` contains `a.pt` and hardlink `b.pt` (same inode). `manifest_of` records both; `tar` stores `b.pt` as `LNKTYPE` (`m.isfile()` is `False`). `verify()` skips `b.pt` via `if not m.isfile(): continue` and reports `b.pt` in `missing` -> `FAILED` on a valid archive.
  - *Symlinks & non-regular members outside `top`*: `manifest_of` silently drops symlinks; `verify()` runs `if not m.isfile(): continue` before checking `m.name`, so unexpected symlinks or directory traversal members (`../../evil`) pass `COMPLETE`.
  - *Truncated/corrupted stream & deadlock*: A truncated `.tar.zst` raises an unhandled `tarfile.ReadError`/`EOFError` in `verify()` instead of returning `status: "FAILED"` (leaking the `zstd` child). Conversely, if `zstd` still has > pipe-buffer bytes of trailing zero padding or appended garbage after tar's two zero EOF blocks, `tarfile` stops reading while `z.stdout` stays open and unread, causing `z.wait()` to deadlock.
  - *Empty directory*: An empty `exp/` (or empty subdirs) produces `want = {}`; even a 0-member tar verifies `COMPLETE`.
  - *Failed promotion*: `archive()` calls `os.replace(out + ".part", out)` *before* `verify(out)`, leaving a corrupted archive at the final `out` path when verification fails.
- **Minimal fix:** Record directories, symlinks (with `readlink` target), and regular/hardlink entries in the manifest; in `verify()`, check every member's normalized path stays inside `top`, verify `m.islnk()` targets exist in `seen` and match the linked file's hash/size, verify symlinks and directories, wrap tar iteration in `try/except (tarfile.TarError, EOFError, OSError)`, drain `z.stdout` to EOF before `z.wait()` (terminating `z` in `finally`), and run `verify(out + ".part")` *before* `os.replace(out + ".part", out)`.

**5. [MEDIUM] `tools/storage/lifecycle.py` — `prune`, `open_paths`, `propose`: TOCTOU and inode blind spots (same-second overwrites, stale `open_paths()`, path-only hardlink checks, non-regular file swap).**
- **Failing scenario:**
  - A `REBUILDABLE` file is overwritten in-place (or replaced with a new file of identical size) within the same 1-second `int(st_mtime)` window: `prune` does not store/re-check `st_ino`, `st_mtime_ns`, or `stat.S_ISREG(st.st_mode)`, so it deletes the new file.
  - `busy = open_paths()` is scanned once before the loop (stale during multi-GB hashing of `REDUNDANT` items), matches by path string rather than `(st_dev, st_ino)` (misses processes that opened the file via a symlink or another hardlink), ignores other users' `/proc/<pid>/fd` on `OSError`, and returns `set()` on macOS.
  - If `/runs/A/ck.pt` (`PROTECTED`) and `/runs/B/ck.pt` (`REDUNDANT`) are hardlinked to the same inode, and `/runs/C/ck.pt` is a separate copy, `propose` proposes `/runs/B/ck.pt` with `retained="/runs/A/ck.pt"` and counts its `allocated` bytes in `proposal["allocated_gib"]` (though `prune` catches `samefile` and skips it). If `/runs/A/ck.pt` is open/referenced and `/cache/link.pt` is a hardlink to it (`REBUILDABLE`), `classify`/`prune` remove `/cache/link.pt` without checking inode-level refs/open FDs.
- **Minimal fix:** Store `inode` and `mtime_ns` in proposals and re-verify `stat.S_ISREG(st.st_mode)`, `st.st_ino`, and `st.st_mtime_ns` in `prune`. Resolve open FDs to `(st_dev, st_ino)` (and re-check per item or after hashing), fail closed if `/proc` is absent, and in `propose` skip any `REDUNDANT` path sharing an inode with its `keep` copy.

**6. [MEDIUM] `tools/storage/lifecycle.py` — `duplicates`: no re-stat around hashing; sparse files inflate `duplicate_gib` and waste I/O.**
- **Failing scenario:** A file changes size or is replaced between `inventory` and `duplicates` (or mid-hash): `duplicates()` records the stale `bytes` from inventory with the new content's hash. Two 10 GiB sparse files (0 bytes allocated) are hashed in full and reported as `duplicate_gib: 10.0` (`main` uses `bytes`, not `allocated`), even though deleting one frees 0 bytes.
- **Minimal fix:** `stat` before and after `hasher(paths[0])` and skip the file if `(st_ino, st_size, st_mtime_ns)` changed or no longer matches the inventory record. Report `allocated` alongside `bytes` and compute `duplicate_gib` from `allocated` (and optionally skip files with `allocated == 0`).

**7. [MEDIUM] `tools/storage/lifecycle.py` — `match` & `config/storage_policy.json`: `fnmatch` `*` crosses `/` and `~/` depends on caller's `$HOME`.**
- **Failing scenario:** Running `classify` or `prune` under a different `HOME` (e.g., `sudo`, cron, or another user) causes `os.path.expanduser("~")` to expand to the wrong home directory, silently disabling every `~/` entry in `protected`! Separately, `fnmatch`'s `*` matches `/` without restriction: any future `REBUILDABLE`/`REDUNDANT` glob like `~/runs/B/*` matches arbitrarily deep nested subdirectories (unlike shell globs) and `*/__pycache__/*` matches anything nested inside a directory of that name.
- **Minimal fix:** Require an explicit `--home` (or infer from the inventory's `root` and fail if `~` rules don't match the inventory prefix), and document/enforce explicit `**` vs single-segment `*` matching (or reject `~` mismatch).

**8. [MEDIUM] `tools/storage/lifecycle.py` — `guard` & `opt`: negative or `NaN` `need_gb` bypasses the disk guard.**
- **Failing scenario:** `lifecycle.py guard out.json nan` (or `-500`): `after = free - nan` is `NaN`; `NaN < reserve_gb` and `NaN < warn_gb` are both `False`, so `guard()` returns `status: "COMPLETE"` and exit `0` even when disk is full! Also `opt()` breaks if flags precede positional args.
- **Minimal fix:** Validate `math.isfinite(need_gb) and need_gb >= 0` (and same for `reserve_gb`, `warn_gb`), exiting non-zero otherwise. Use `argparse`.

**Do the tests really exercise the destructive paths?**
Partially, with major blind spots. `tests/test_storage_lifecycle.py` *does* invoke `L.prune()` on real files in `tmp_path` and checks 7 skip conditions, **but**:
- It never calls `main(["prune", ...])` (so the missing `--policy` bug goes completely untested).
- It always injects a fake `is_open` set, never exercising `open_paths()`.
- It never tests the `REBUILDABLE` + `REDUNDANT` duplicate pair (where both copies get deleted), same-second overwrites, symlinks (in `refs`, `prune`, or `archive`), internal hardlinks in `archive`/`verify`, or a genuinely truncated/corrupted `.tar.zst` archive (it only mutates `.manifest.json`).

**Verdicts (Section 1):**
- `tools/storage/lifecycle.py`: **HOLD / DO NOT RUN `prune` OR RELY ON `archive`/`verify` UNTIL FIXED** (1 BLOCKER, 3 HIGH, 4 MEDIUM).
- `tests/test_storage_lifecycle.py`: **NEEDS EXPANSION** (misses CLI `prune`, `REBUILDABLE`+`REDUNDANT` deletion, hardlink archives, truncated streams, symlinks, non-ASCII refs).
- `config/storage_policy.json`: **ACCEPTABLE WITH CAVEAT** (no `REDUNDANT` rules yet, so current blast radius is limited to caches; `~/` expansion fragility lives in `lifecycle.py`).
- `docs/storage.md`: **MINOR UPDATE NEEDED** (document `--policy` requirement for `prune`, `GiB` vs `GB` consistency, and the `150 GiB` reserve conflict with `NIGHT_PLAN.md`).

---

### 2. `tools/coordinator/broker.py`, `tools/coordinator/tick.sh`, `tests/test_broker.py`

**9. [BLOCKER] `tools/coordinator/broker.py` — `main`: no lock between reading queues/budget/disk/pause and invoking `qadd`.**
- **Failing scenario:** Two concurrent `broker.py release` calls (e.g., overlapping ticks or operator + agent) both see 78.0 h used (ceiling 80 h) and 180 GiB free (reserve 150 GiB). Each releases entries totaling 1.5 h and 25 GiB. Both pass `budget_guard.py` (`79.5 <= 80`) and disk (`155 >= 150`), and both call `qadd` -> committed work is 81.0 h (over ceiling) and 130 GiB remaining (below reserve). Similarly, if the owner creates `PAUSE` while `peer_refresh` (up to 180s) or `budget_guard` (up to 300s) is running, `broker.py` still runs `qadd` because `paused` was only checked before `budget()`.
- **Minimal fix:** Acquire an exclusive `fcntl.flock` lock on a broker lockfile before reading state and hold it until `qadd` finishes; re-check `os.path.exists(cfg["pause_file"])` immediately before `qadd`.

**10. [BLOCKER] `tools/coordinator/tick.sh` — `digest` / `last_digest`: saves the PRE-turn digest after a successful turn, causing write-mode turns to re-trigger on every tick until the daily cap is exhausted.**
- **Failing scenario:** `UPB_TICK_MODE=write`. Before turn 1, `HEAD=H0`, `STATE.md=S0` -> `digest=D0`. Turn 1 succeeds and updates `STATE.md` / commits `H1` (or releases a queue entry). `tick.sh` writes **`D0`** (the stale pre-turn digest) to `$S/last_digest`. On tick 2, nothing changed externally, but the current digest is `D1 != D0`, so tick 2 does NOT skip and launches turn 2; if turn 2 writes again (`D2`), tick 3 launches turn 3, looping until `MAX` (24 turns/day) is hit. Even if turn 2 is a no-op, every write turn always wastes an extra unnecessary turn.
- **Minimal fix:** Extract digest computation into a function `compute_digest`, and after `rc == 0`, compute `post_digest=$(compute_digest)` and write `post_digest` to `$S/last_digest`.

**11. [HIGH] `tools/coordinator/broker.py` — `select` & `decide`: budget and disk guards can be bypassed via substring tricks, the `-GATE` exemption, and `NaN` JSON numbers.**
- **Failing scenario:**
  - *Substring check*: A GPU entry with `"command": "# budget_guard.py\nbash train.sh"` or `"python3 budget_guard.py ...; bash train.sh"` (`;` instead of `&&`, ignoring guard failure) passes `"budget_guard.py" in e["command"]`.
  - *`-GATE` exemption*: An entry named `"R10-TRAIN-GATE"` with `estimate_h: 10.0` and `"command": "bash train.sh"` completely skips the `budget_guard.py` check because of `and not e["id"].endswith("-GATE")`.
  - *`NaN` / `bool`*: Python's `json.load()` accepts `NaN` by default! An entry with `"expected_gib": NaN` passes `isinstance(..., (int, float))` and `expected_gib < 0` (`False`), then `free_gib - NaN < reserve_gib` is `False` -> bypasses the disk guard. With `"estimate_h": NaN`, `estimate_h < 0` and `estimate_h > 0` are both `False`, bypassing the `budget_guard.py` check too. (`bool` is also a subclass of `int`.)
- **Minimal fix:** Pass `parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c))` to `json.loads`, reject `isinstance(v, bool)` and non-finite floats, remove the `-GATE` exemption, and require the command (or preflight) to actually invoke `cfg["budget_guard"]` chained with `&&` (or `set -e;` in preflight) with a numeric ceiling `<= cfg["ceiling_h"]` (better: broker checks exact structured guard prefix).

**12. [HIGH] `tools/coordinator/broker.py` — `main`, `select`, `approved`: plan TOCTOU, peer-queue dependency leak, pre-refusal side effect, and inline-comment approval trick.**
- **Failing scenario:**
  - *Plan TOCTOU*: `main()` opens `plan_p` twice (`sha256_file(plan_p)` then `json.load(open(plan_p))`). Swapping `plan_p` between the two reads executes an unapproved plan under the approved hash.
  - *Peer-only dependency*: `select()` receives `queued = mine_ids | peer_ids`, so an entry depending on an ID that only exists on the *peer* machine passes `d in known` and gets added to `mine`, where its dependency never exists.
  - *Refusal mutates state*: `peer_refresh` runs *before* checking `PAUSE`, plan approval, or `select()`, so a refused `release` still hits the network and overwrites the peer snapshot files.
  - *Approval parsing*: An approvals line `<sha256>  # revoked` or `<sha256>  DO NOT RUN` has `len(parts) == 2` and `parts[1].strip()` non-empty, so `approved()` treats it as approved!
  - *Uncaught exceptions / unlogged calls*: Invalid JSON in `plan_p` or missing CLI args (`broker.py release` / `status` / `hold`) crash without logging; `status` is never logged at all despite the docstring; `hold` passes unchecked `ids` (including `--flags` or empty list) to `qhold`.
- **Minimal fix:** Read `plan_p` bytes once (`raw = open(plan_p, "rb").read()`) and hash + `json.loads` from `raw`. Pass `mine_ids` and `all_ids` separately to `select()` (duplicate check against `all_ids`, dependency check against `mine_ids | set(ids)`). Check `PAUSE`, approval, and `select()` *before* running `peer_refresh` or `budget()`. Reject `parts[1].lstrip().startswith("#")` in `approved()` (or require a strict regex). Validate `argv` lengths and `ids` format, and log `status` and parse errors.

**13. [HIGH] `tools/coordinator/tick.sh`: FD 9 lock leak to agent children, failure path that neither counts nor pauses, daily cap reset on empty state file, and silent always-skip on `sha256sum` failure.**
- **Failing scenario:**
  - *FD 9 lock leak*: `exec 9> "$S/tick.lock"; flock -n 9` does not close FD 9 when invoking `bash "$AGENT"`. If the agent or an LLM CLI spawns a lingering background helper, that child inherits FD 9 and holds the lock indefinitely -> every future tick refuses with `"another tick is running"`.
  - *Failure path that neither counts nor pauses (`set -u` trap)*: If `$S/failures` exists and is 0 bytes (e.g., interrupted non-atomic `echo >` or disk-full write), `$(cat "$S/failures" 2>/dev/null || echo 0)` returns `""` (exit 0). Then `fails=$(( + 1 ))` fails with a bash arithmetic syntax error; because `set -e` is off, execution continues to `echo "$fails"`, which aborts under `set -u` (`fails: unbound variable`) — the failure is neither counted nor paused!
  - *Daily cap reset*: For the exact same reason, an empty `$S/turns_$DAY` evaluates `turns=""` -> `(( "" < MAX ))` is `0 < 24` (`True`) and writes `1`, resetting the daily cap.
  - *Digest always skips*: If `sha256sum` fails or is missing (because `set -e` is off), `digest=""`. Before the first turn, `$(cat "$S/last_digest" 2>/dev/null)` is also `""`. `[[ "" == "" ]]` is `True` -> every tick skips forever with `"nothing changed"` and exit 3!
- **Minimal fix:** Run the agent with `9>&-` (`bash "$AGENT" ... 9>&-`). Validate `turns` and `fails` as unsigned integers (`[[ "$turns" =~ ^[0-9]+$ ]] || turns=0`, and treat corrupt `failures` as `2` to fail closed). Write state files atomically via `tmp` + `mv`. Abort/refuse if `[[ ! "$digest" =~ ^[0-9a-f]{64}$ ]]`.

**14. [MEDIUM] `tools/coordinator/tick.sh`: JSONL corruption in `say()`, unquoted `UPB_TICK_QUEUES`, unguarded `$HOME` under `set -u`, disconnected `PAUSE` files, and cwd assumption.**
- **Failing scenario:**
  - A multi-line or quoted `$S/PAUSE` file causes `say refused "pause file $S/PAUSE: $(head -c 200 "$S/PAUSE")"` to write raw newlines / unescaped `"` into `log.jsonl`, corrupting the log.
  - Unquoted `for q in ${UPB_TICK_QUEUES:-}` performs pathname glob expansion and breaks on spaces; if `UPB_TICK_QUEUES` is empty, queue changes never trigger turns.
  - In a minimal cron environment with `HOME` unset, `S=${UPB_TICK_STATE:-$HOME/upb-broker/tick}` aborts with `HOME: unbound variable`.
  - Running `tick.sh` from a subdirectory passes `git rev-parse --show-toplevel`, then silently skips `STATE.md` and fails to find `tools/coordinator/run_agent.sh`.
  - `$S/PAUSE` (`~/upb-broker/tick/PAUSE`) is separate from `broker.py`'s `pause_file` unless manually pointed to the same path.
- **Minimal fix:** Emit `log.jsonl` via `python3 -c 'import json,sys; ...'` (or strip/escape quotes and newlines). Read `UPB_TICK_QUEUES` with `set -f` (or `read -ra`). `cd "$(git rev-parse --show-toplevel)"` after checking git. Point both `tick.sh` and `broker.py` to the same pause file.

**Minimal OS-level measure to make the broker a real access control:**
Run the broker under a dedicated Unix user (`upb-broker`) that owns the queue files, broker log, and lockfile, with `approvals`, `config.json`, `budget_ceiling.json`, and `broker.py` owned by `root` (or the human owner, mode `0644`/`0755`, read-only to both `upb-broker` and the agent). Run the unattended agent as a separate unprivileged user (`upb-agent`) with no write access to queues, `approvals`, `PAUSE`, or broker code. Expose only the broker to `upb-agent` via a single `sudoers` entry (`upb-agent ALL=(upb-broker) NOPASSWD: /usr/bin/python3 /opt/upb-broker/broker.py *` with `Defaults env_reset` and **hardcoded/ignored `UPB_BROKER_CONFIG`** so the agent cannot supply its own config/approvals/qadd), or via a small Unix-domain socket daemon running as `upb-broker` validating `SO_PEERCRED`.

**Verdicts (Section 2):**
- `tools/coordinator/broker.py`: **HOLD / FIX BEFORE UNATTENDED USE** (1 BLOCKER, 2 HIGH).
- `tools/coordinator/tick.sh`: **HOLD / FIX BEFORE UNATTENDED USE** (1 BLOCKER, 1 HIGH, 1 MEDIUM).
- `tests/test_broker.py`: **CLEAN FOR WHAT IT TESTS, BUT INCOMPLETE** (misses write-mode digest loop, FD 9 lock leak, concurrent `broker` races, `NaN`/substring guard bypasses, corrupt state files, and `tick.sh` tests are skipped on macOS).

---

### 3. `experiments/r9/next/eos_label_dump.py`, `tests/test_eos_label_dump.py`, `eos_replay.label_item`

**15. [BLOCKER] `experiments/r9/next/eos_label_dump.py` — `align_last` & `label`: a truncated utterance followed by babble gets a confident, unrejected label because substitution onto babble ties deletion.**
- **Failing scenario:** `ref = [1, 2, 3, 4, 5, 6]`; the model truncates before the last phone and babbles to the cap: `hyp = [1, 2, 3, 4, 5, 9, 9, 9]`. In `align_last`: `d[5][5] = 0`, so at `k = 6` (`hyp[5] = 9`), `cost = 0 + 1 = 1` (`exact = False`). Meanwhile `deleted = min(d[5]) + 1 = 1`. Because the deletion check uses strict `<` (`if best is None or deleted < best[3]:`), `1 < 1` is `False`! `align_last` returns `{"hyp_index": 5, "matched_last": False, "errors_to_end": 1}`. Then `label()` computes `err = 1/6 = 0.167 < 0.5`, passes `last_phone_aligned=True` to `label_item` (which never checks `matched_last`), and emits a confident `reject: None` label on a truncated item. (Note: `tests/test_eos_label_dump.py` line 46 even weakened its assertion with `or ... ["last_phone_exact"] is False`, masking this.)
- **Minimal fix:** Require exact match for the last phone (`if not best_exact` or reject whenever `not a["matched_last"]`), and require `best_cost < deleted` (strictly better than deleting the last phone).

**16. [BLOCKER] `experiments/r9/next/eos_label_dump.py` — `align_last`: when the final phone also occurred earlier in the text, tie-breaking `(cost, not exact, k)` snaps the content end to the EARLIER phone, directly teaching truncation.**
- **Failing scenario (two variants, both verified by hand):**
  1. *Complete speech with 1 recogniser deletion + 1 final-phone substitution* (`ref = [1, 2, 3, 4, 5, 4]`, `hyp = [1, 2, 3, 4, 8, 9, 9]`, where phone `4` recurs near the end and `5` was dropped while final `4` was recognised as `8`):
     At `k = 4` (the earlier `4`, 2 phones early): `cost = d[5][3] + 0 = 2`, `exact = True`, `key = (2, False, 4)`.
     At `k = 5` (actual end `8`): `cost = d[5][4] + 1 = 2`, `exact = False`, `key = (2, True, 5)`.
     `deleted = d[5][4] + 1 = 2`.
     `(2, False, 4)` wins! `align_last` returns `hyp_index = 3, matched_last = True, errors_to_end = 2`, `err = 2/6 = 0.333 < 0.5` -> `reject: None`, placing `end_min == end_max` two phones *before* the end of the utterance!
  2. *Cut utterance*: `ref = [1, 2, 4, 3, 4]`, truncated after `[1, 2, 4]` + babble `[9, 9, 9]`. `k = 3` (`hyp[2] = 4`) gives `cost = 2, exact = True` vs `deleted = 2` -> returns `hyp_index = 2, matched_last = True, err = 0.4 < 0.5` -> `reject: None`!
  3. *Dropped final word on a longer utterance*: `ref = [1,2,3,4,5,6,10,7,8,9,10]`, cut after `10` + babble `[99, 99]`. Matches `ref[-1]=10` to `hyp[6]=10` with `errors_to_end = 3`, `err = 3/11 = 0.273 < 0.5`, `matched_last = True`, `reject: None` — even though the last 4 phones (36% of the text) were never spoken!
- **Minimal fix:** Do not allow an unconstrained prefix alignment with only a global error rate. Backtrack the optimal alignment and enforce a **suffix integrity gate**: require the last `K` reference phones (e.g., `K = min(4, n)`) to align with high local accuracy (e.g., at most 1 error in the last 4 phones, and the last 2 phones not deleted), and reject if the next best exact match for `ref[-1]` later in `hyp` has equal or within-1 cost (ambiguous end).

**17. [HIGH] `eos_replay.label_item` & `experiments/r9/next/eos_label_dump.py` — `label`: `non_speech_tail` sets `end_min == end_max == last_phone_end_s` (zero post-CTC margin) on spiky CTC frame times, teaching truncation of the final phone.**
- **Failing scenario:** Almost every item in a head-silenced dump runs to the frame cap with babble (`energy_end_s > last_phone_end_s + 0.5`), triggering `label_item`'s `non_speech_tail` branch: `end_min = end_max = last_phone_end_s`. In `eos_label_dump.py`, `last_phone_end_s = (last_ctc_frame + 1) * 0.02`. Wav2Vec2 CTC emits spiky 1–2 frame activations near the onset/center of a phone, while the acoustic body/release of a final vowel or fricative continues 80–250 ms past the last non-blank frame. With `end_min == end_max == last_phone_end_s`, the acoustic tail of the final phone itself is labelled as "stop now", directly training the stop head to clip final phones.
- **Minimal fix:** For `non_speech_tail` items, keep a conservative unlabelled buffer above `last_phone_end_s`: `end_min = last_phone_end_s`, `end_max = min(duration_s, round(last_phone_end_s + tail_margin_s, 3))` (e.g., `tail_margin_s = 0.15`–`0.25s`, or validated against clean non-capped items' `energy_end_s - last_phone_end_s` distribution).

**18. [HIGH] `experiments/r9/next/eos_label_dump.py` — `align_last` & `label`: `max_phone_error = 0.5` is too permissive, and a stray match in babble can label a cut item late.**
- **Failing scenario:**
  - *Babble emits final phone*: `ref = [1, 2, 3, 4, 5, 6]`, cut after `5`, babble emits `[9, 6, 9]`: `hyp = [1, 2, 3, 4, 5, 9, 6, 9]`. At `k = 7` (`hyp[6] = 6`), `cost = d[5][6] + 0 = 1, exact = True`, beating `k = 6` (`cost = 1, exact = False`) and tying `deleted = 1`. The cut item gets `matched_last = True`, `err = 1/6`, `reject: None`.
  - *Garbled item*: With `max_phone_error = 0.5`, an utterance with 49% phone error rate across the text (heavily garbled or half-hallucinated) passes as a valid stop-head training label.
- **Minimal fix:** Tighten `max_phone_error` (e.g. `<= 0.25`–`0.30`) and combine with the suffix integrity check from Finding 16 (specifically forbidding insertions immediately before the final phone without penalty / requiring the last 2 phones to be adjacent within a small frame gap, e.g. `<= 0.25s`).

**19. [MEDIUM] `experiments/r9/next/eos_label_dump.py` — `energy_end` & `main`: no absolute silence floor, click sensitivity, `NaN` crash, duplicate IDs, and unverified `neutral=True` symbol parity.**
- **Failing scenario:**
  - *No absolute floor*: A silent clip with `-80 dBFS` dither/hum has `max(rms) > 0`, so `floor = max(rms) * 10**(-35/20)` matches the noise at the end of the file and returns `energy_end = duration_s` instead of `None`.
  - *Single late click*: One 20 ms pop at `18.5s` after clean silence from `1.2s` forces `non_speech_tail = True`, collapsing the `[end_min, end_max]` band.
  - *`NaN` audio*: `NaN` samples cause `max(...)` on the filtered generator to raise `ValueError`.
  - *Duplicate IDs*: Passing multiple `DUMP_DIR`s with overlapping `(condition, filename, seed)` writes duplicate IDs into `OUT_ITEMS.jsonl`.
  - *Symbol-space parity (verify against `kab_probe.py`)*: `main()` maps `ref` via `to_ids(..., voc, neutral=True)`, while `hyp` uses raw CTC `argmax` vocab IDs. If `neutral=True` collapses pair symbols in `ref` to one canonical ID without applying the same mapping to `hyp`, valid pair phones in `hyp` are miscounted as substitutions.
- **Minimal fix:** Add an absolute RMS floor (e.g., `1e-4` / `-80 dBFS`) and require e.g. 2 consecutive frames above floor (or guard `NaN`); reject duplicate item IDs in `main()`; apply the exact same symbol equivalence map to `hyp` if `to_ids(..., neutral=True)` remaps IDs.

**Verdicts (Section 3):**
- `experiments/r9/next/eos_label_dump.py`: **BLOCK / DO NOT TRAIN STOP HEAD ON THESE LABELS UNTIL FIXED** (2 BLOCKER, 2 HIGH, 1 MEDIUM).
- `tests/test_eos_label_dump.py`: **WEAK / MASKS BUGS** (line 46 explicitly allows a cut utterance to pass unrejected via `or ... last_phone_exact is False`, and never tests repeated-final-phone early snapping or babble after a cut).

---

### 4. `experiments/r9/next/make_night5_entries.py`, `tests/test_night5_entries.py`, `reviews/20261211_evening/NIGHT_PLAN.md`

**20. [BLOCKER] `experiments/r9/next/make_night5_entries.py` — `worker1` & `worker2`: a parent or `-GATE` failure deadlocks the rest of the lane because downstream blocks depend on `EVAL`/`panel` entries behind `HELD` (`LEDGER`) `TRAIN` entries.**
- **Failing scenario:** Suppose `R10u-REL1-PARENT` fails on worker 2. `R10n-RELS-GATE` has `allow_dependency_status: ["PASS"]`, so it does not run and never unholds `R10n-RELS-R10-REL1-XZ-TRAIN` (which is `status: "HELD", held_reason: "LEDGER..."`). Because `TRAIN` stays `HELD`, `R10n-RELS-R10-REL1-XZ-EVAL-EMA` never reaches any `FINAL` state. `R10u-REL2-PARENT` depends on `R10n-RELS-R10-REL1-XZ-EVAL-EMA` -> **`REL2` never starts, blocking the entire rest of worker 2!** The exact same deadlock occurs on worker 1 if `R10u-P2H-PARENT` fails (`R10r-XZ2-HYBP2-XZ` never reaches `FINAL` -> all 5 peer fetches/panels never start), or if `XJF-GATE` / `XZS-GATE` fails. This directly violates `NIGHT_PLAN.md` ("A failed or inconclusive block does not stop a lane"; "A relational parent fails -> the other map still runs").
- **Minimal fix:** Either (a) give each block's first entry a `depends` that only waits on entries guaranteed to reach `FINAL` (or have the queue runner cascade `SKIPPED`/`BLOCKED` through `LEDGER`-held entries when their `-GATE` is `BLOCKED`/`FAILED`, and verify that in tests), or (b) add a lightweight `STAGE-DONE` sentinel (or depend on `REL1-PARENT` with `FINAL` and sequence via queue priority/order when `RELS` is skipped).

**21. [HIGH] `experiments/r9/next/make_night5_entries.py` — `worker1`: missing fetch & `zˤ` panel entries for the `W2-REL1` and `W2-REL2` parents — the first validity gate in `NIGHT_PLAN.md` cannot be evaluated.**
- **Failing scenario:** `NIGHT_PLAN.md` states for `REL1`/`REL2`: *"Validity gates first: **the parent does not separate zˤ from z**; the SEEN arm acquires zˤ..."*. For `P2H`, `worker1()` explicitly adds `day.panel(L, "XZ2", "HYBP2-PE", ck, ["R10n-P2H-GATE"], ema=True)`. For `REL1` and `REL2`, `worker1()` only fetches and panels the arms (`R10-REL1-A4K`, `R10-REL1-XZ`, `R10-REL2-A4K`, `R10-REL2-XZ`) — it never fetches `W2-REL1` or `W2-REL2` parent checkpoints and never runs the `XZ2` panel on them. Both relational stages will finish with their primary validity gate unmeasured (`INCONCLUSIVE`).
- **Minimal fix:** Add fetch + `XZ2` panel entries (with `ema=True`, matching `HYBP2-PE`) for both `W2-REL1` and `W2-REL2` parent checkpoints to worker 1's peer block (accounting for +10 GB disk on worker 1).

**22. [HIGH] `experiments/r9/next/make_night5_entries.py` — `worker1` & `worker2`: release conditions from `NIGHT_PLAN.md` are not enforced by dependencies, preflights, or distinct hold reasons.**
- **Failing scenario:**
  - `R10u-RELP-CANARY` fails (broken map injection). `R10n-XJF-GATE` depends on `R10u-RELP-CANARY` with `allow_dependency_status: FINAL`, so `XJF` runs and passes. `R10u-REL1-PARENT` depends only on `R10n-XJF-R10-FLAT-XJ-EVAL-EMA` (NOT on the canary) and its `preflight` never inspects the canary's output (`STOPPED_EARLY`, `derangement.calls == 1`). If `night5_w2.json` is released as a batch (or `REL1` is unheld without checking), `REL1-PARENT` trains on a failed canary.
  - On worker 1, `XZS` depends on `R10r-XZ2-HYBRID-XJ` — not on the necessity jobs or the extended causal / plain-z cells listed ahead of `XZS` in `NIGHT_PLAN.md` — so releasing `XZS` lets it jump ahead of extended causal cells or run before necessity finishes.
  - Every non-`TRAIN` entry gets the identical generic `OWNER` hold reason instead of naming its specific release gate.
- **Minimal fix:** Add the canary audit check (or require an explicit canary-verified sentinel / `R10u-RELP-CANARY` `STOPPED_EARLY` status) to `REL1-PARENT` and `REL2-PARENT` preflights; chain `XZS` after the extended causal / necessity block (or encode the exact release condition in each entry's `held_reason`, e.g. `GATE: canary STOPPED_EARLY + necessity non-refuted`).

**23. [HIGH] `experiments/r9/next/make_night5_entries.py` — `worker1`: serial 7-hour (`25200s`) peer fetches stall the peer block for up to 14 hours if a worker-2 run fails, and a failed fetch can block subsequent fetches.**
- **Failing scenario:** Worker 2's `REL1-PARENT` fails (or `R10-FLAT-XJ` fails). On worker 1, `R10u-FETCH-R10-REL1-A4K` runs `fetch_peer_ckpt.sh R10-REL1-A4K 1000 25200`, waiting **7 hours** for a checkpoint that will never be produced; then `R10u-FETCH-R10-REL1-XZ` waits **another 7 hours** (14 hours total), blowing past worker 1's 08:30 UTC keeper window so `REL2`'s completed arms are never fetched or read. Worse, each next `FETCH` depends on the previous `panel` (`prev = e["id"]`); if `day.panel` requires `fid` to be `PASS` and stays `PENDING` on a `FAILED` fetch, all later fetches are permanently blocked.
- **Minimal fix:** Make `fetch_peer_ckpt.sh` inspect the peer queue snapshot (fail fast if the producer entry on worker 2 is `FAILED`/`BLOCKED`/`SKIPPED`), reduce the blind wait timeout, and ensure `panel` transitions to `SKIPPED`/`BLOCKED` (or chain fetches independently of failed panels) so a missing `REL1` arm cannot delay `REL2`.

**24. [HIGH] `reviews/20261211_evening/NIGHT_PLAN.md`: reading rules permit asymmetric panel-discarding, unsupported sufficiency/equivalence claims, and over-interpretation of 1-seed / unmatched-parent controls.**
- **Failing scenarios (over-reading):**
  1. *Asymmetric `XZS` rule*: *"Mixed between the two panels = INCONCLUSIVE on the 57-token panel; read the zˤ panel alone."* If `sˤ` agrees with `zˤ`, both panels count as positive evidence; if `sˤ` contradicts `zˤ`, `sˤ` is discarded as inconclusive and `zˤ` is read alone (one-sided confirmation bias). Also, *"and the flat arm's sˤ result of the day was interpolation from zˤ"* over-reads a 2-segment holdout `{zˤ, sˤ}` without a matched 2-segment holdout control (e.g. `{sˤ, tˤ}`): losing any second emphatic / pair could drop `sˤ`.
  2. *`REL1`/`REL2` equivalence over-read*: *"hybrid − relational small with an interval spanning zero: modifier-lane relations suffice for the held-out marked rate"*. On 1 seed and 150 tokens, a wide CI spanning zero (e.g. `+0.12 [-0.02, +0.26]`) is low power, not sufficiency; claiming "relations suffice" contradicts the very next sentence ("Not an equivalence") and project rule 1 ("an interval containing zero is not equivalence").
  3. *Unquantified thresholds & missing negative controls*: Necessity ("near the untouched arm's", "at FA level") and Sufficiency ("well above") have no pre-registered numeric margins or CI rules; Sufficiency omits an alignment-coverage / unread-token check and Necessity omits checking plain-twin FA under the intervention (plus adding a random vector increases norm, unlike subtracting a feature). `XJH` "inside spread (0.71–0.81)" ignores twin FA; `P2H` compares a 2nd hybrid parent against a single flat parent (`W2-FLAT`) rather than a 2nd flat parent, so it cannot establish parent-independent hybrid-vs-flat advantage.
- **Minimal fix:** Pre-register numeric thresholds and paired CI rules before results; make the `XZS` mixed-panel rule symmetric (mixed = mixed / inconclusive for the joint claim, or pre-specify `zˤ` as the sole primary endpoint and `sˤ` as exploratory *before* seeing results, regardless of agreement); downgrade the `REL` spanning-zero conclusion to "no difference detected at 1-seed power; equivalence untested"; add coverage and twin-FA checks to Sufficiency and `XJH`; scope `P2H` claims strictly to "hybrid held-out level replicated on a 2nd hybrid parent (flat parent variance untested)".

**25. [MEDIUM] `experiments/r9/next/make_night5_entries.py`, `tests/test_night5_entries.py`, `NIGHT_PLAN.md`: `P2H-PARENT` incomplete `fail_statuses`, disk reserve lowered below policy, fallback ceiling inconsistency, and missing option-string test.**
- **Failing scenario:**
  - `R10u-P2H-PARENT` sets `fail_statuses: ["FAILED", "STOPPED"]`, unlike `REL1`/`REL2`'s `PARENT_FAIL` (which includes `"STARTED"`, `"STOPPED_EARLY"`, `"TRAINER_CRASHED"`, etc.). A crash leaving `"STARTED"` in `results.json` is not recognized as failed until the 6-hour timeout (`21600s`).
  - `NIGHT_PLAN.md` uses a `100 GB` disk reserve and estimates `~60 GB` on worker 1 (`196 GB` free). Actual worker 1 new files (`XZS` 2×5 + `P2H` 25 + 2×5 + 5 peer fetches ×5 + panels/EOS ≈ **75 GB**, or **85 GB** with `REL1`/`REL2` parent fetches) drop free space to ~111–121 GB — **below the 150 GiB critical reserve** in `config/storage_policy.json` and `docs/storage.md`.
  - `test_night5_entries.py` checks `" 80 " in cmd or " 60 " in cmd`, hiding that `day.guard`/`day.panel` still pass fallback ceiling `60` instead of `80` (fails at 60 h if `budget_ceiling.json` is missing).
  - Option strings `NOZD` (`--exclude-donor-segments zˤ,ðˤ --twin-pairs q:k,ħ:h,tˤ:t,sˤ:s,rˤ:r`) and `NOZS` (`--exclude-donor-segments zˤ,sˤ --twin-pairs q:k,ħ:h,ðˤ:ð,tˤ:t,rˤ:r`) **do agree** with each other, but `test_night5_entries.py` never asserts `"ðˤ:ð" not in ...` and `"zˤ:z" not in ...` for `XJF`.
- **Minimal fix:** Use `PARENT_FAIL` (or the wrapper's full failure status set) on `P2H-PARENT`; align `day.CEILING_H` to `80`; reconcile the 100 GB vs 150 GiB reserve explicitly (or free space on worker 1 before releasing `P2H`/fetches); add the `ðˤ:ð`/`zˤ:z` exclusion assertions on `XJF` in `test_night5_entries.py`.

**Verdicts (Section 4):**
- `experiments/r9/next/make_night5_entries.py`: **HOLD / FIX BEFORE RELEASING `REL1`, `REL2`, `P2H`, OR `PEER`** (1 BLOCKER, 3 HIGH, 1 MEDIUM). (`XJF` and `XZS` option strings are consistent.)
- `tests/test_night5_entries.py`: **NEEDS EXPANSION** (test `HELD`-gate deadlock cascade, `REL1`/`REL2` parent panels, `XJF` twin-pair exclusions, and `80` fallback ceiling).
- `reviews/20261211_evening/NIGHT_PLAN.md`: **REVISE READING RULES & DISK ESTIMATE BEFORE RESULTS** (1 HIGH, 1 MEDIUM).
