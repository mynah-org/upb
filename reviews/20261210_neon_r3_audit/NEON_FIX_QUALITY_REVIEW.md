### 1. Defects in IN-USE Parts (B, C, `budget_guard`, `audit_ledger`)

1. **[BLOCKER] Part C — `acq/xz/xz_table.py: main()` (FA sensitivity interval is inverted relative to its label)**
   - **Scenario:** With `--against REF`, `fa_minus_ref_sensitivity` computes `[fa[plain] - fb[marked], fa[marked] - fb[plain]]`. For false alarm, lower is better, so `flo = fa[plain] - fb[marked]` is the *best* case for the system (missing tokens are non-FA for system, FA for ref) and `fhi = fa[marked] - fb[plain]` is the *worst* case against the system. Yet stdout prints `all expected tokens, missing against / for the system: recall {lo} .. {hi}, FA {flo} .. {fhi}` (and the docstring promises worst case first, best case second). A reader checking the worst-case FA difference reads `flo` (the best case), potentially missing a large FA regression.
   - **Minimal fix:** Either compute and print FA as `[against, for]` (`[fa[marked] - fb[plain], fa[plain] - fb[marked]]`) or change the label to explicitly state numeric range `[min, max]` (`min .. max`, noting lower is better for FA).

2. **[BLOCKER] Part C — `acq/xz/xz_table.py: coverage()`, `load()`, `main()` (expected inventory mis-counts, silently reports 100% coverage without `real`, and subtracts mismatched denominators)**
   - **Scenario A (missing `real`):** `coverage()` guards with `if not real and not model: return None`. If an export has `"j"` on model tokens but no `role == "reference"` records (or all real recordings failed alignment), `real` is empty, `expected = len(set() | model) = len(model)`, `missing = 0`, and `xz_table.py` prints 100% coverage and zero-width bounds even when half the generated files failed to score.
   - **Scenario B (real abstentions & unscored tokens):** `load()` ignores `rec == "file", role == "reference", status != "ok"` (never reported in `files_not_scored`) and skips all `status != "ok"` tokens. Any token unscored on both real and model vanishes from `expected`, inflating coverage and narrowing bounds.
   - **Scenario C (mismatched denominators in paired sensitivity):** Suppose `real` missed 10 tokens of one sentence, ref B scored all 100 tokens (`expected_B = 100, missing_B = 0`), and system A missed those 10 (`expected_A = 90, missing_A = 0`). `recall_minus_ref_sensitivity` subtracts `hits_A / 90 - hits_B / 100` (different inventories!) and reports zero missing-sample uncertainty (`0` width) even though A missed 10 tokens B scored.
   - **Minimal fix:** Return `None` in `coverage()` when `not real` (not `not real and not model`); track and print reference file abstentions in `load()`; for `--against REF`, compute paired sensitivity bounds over a shared expected universe `U = real_A | real_B | model_A | model_B` (or fail/warn if `real_A != real_B`).

3. **[BLOCKER] Part B — `ops/qsave_final_only.py: rewrite()` (corrupts compound shell commands)**
   - **Scenario:** `queue_worker.py` runs commands via `bash -lc`. If a queued training command chains evaluation, logging, or cleanup (e.g., `bash run_acq3_train.sh --steps 1000 --save-every 250,500,1000 && bash run_eval.sh ...` or `... | tee train.log`), `new += " --no-initial-save"` appends `--no-initial-save` to the *trailing* command (`run_eval.sh` or `tee`), NOT to `run_acq3_train.sh`. `run_acq3_train.sh` still writes the step-0 checkpoint (missing the disk savings), and `tee` / `run_eval.sh` crashes on the unknown flag—aborting immediately or wasting the whole GPU run. If a command has two `run_acq3_train.sh` invocations, only the first `--save-every` is rewritten.
   - **Minimal fix:** Insert `--no-initial-save` directly at the `--save-every` match (`f"--save-every {steps[-1]} --no-initial-save"` when absent) instead of appending to `new`, and refuse (return `None`) if `command` contains multiple `run_acq3_train.sh` occurrences.

4. **[BLOCKER] Part D — `v3/budget_guard.py: main()`, `authorised_ceiling()` (unreadable peer queue and corrupt ceiling file fail OPEN)**
   - **Scenario A:** When `audit/budget_ceiling.json` does not exist, line 89 (`if authorisation and "ceiling_h" in authorisation and unreadable:`) is `False`. If the peer queue snapshot is missing or corrupt (`h is None`), `queues[0] not in unreadable` is still `True`, so `budget_guard` silently charges `0.0h` for the peer (with `peer_margin_h = 0.0`) and exits `0` (`COMPLETE`), releasing stages over the campaign ceiling. (Line 87 is also dead code superseded by line 88.)
   - **Scenario B:** If `audit/budget_ceiling.json` exists—e.g., the owner lowered the ceiling to halt spending—but has a syntax typo, `authorised_ceiling()` catches `Exception`, sets `authorisation = {"file": ..., "ignored": ...}` (no `"ceiling_h"` key), reverts to the higher `command_ceiling` with `margin = 0.0`, and disables the `unreadable` peer check.
   - **Minimal fix:** Fail closed (`ok = False`) whenever ANY specified queue in `queues` is unreadable, regardless of `authorisation`; and fail closed when `ceiling_file` exists (`os.path.exists`) yet cannot be parsed/validated.

5. **[BLOCKER] Part D — `v3/audit_ledger.py: evidence_problems()` (`where == "repo"` tests for a later revision are checked against `final_revision`)**
   - **Scenario:** Lines 226–227 check `data.get("git_commit") != final.get("repo_commit")` and `data.get("tree_digest") != final.get("repo_tree_digest")` using `final` instead of `revisions[rev]`. For a stage bound to a later revision (e.g., rev 5), valid repo tests produced on rev 5's commit are rejected (stranding the stage), whereas stale repo tests from `final_revision`'s commit are accepted as rev 5 evidence.
   - **Minimal fix:** Look up `rev_spec = revisions[rev]` and compare `git_commit` and `tree_digest` against `rev_spec.get("repo_commit")` and `rev_spec.get("repo_tree_digest")`.

6. **[HIGH] Part B — `ops/qundepend.py: main()`, `stage_of()` (drops real cross-stage dependencies; broken same-stage guard)**
   - **Scenario A:** `qundepend.py` never inspects `allow_dependency_status` or `requires_artifacts`. Passing a cross-stage entry that genuinely requires its dependency to `PASS` (or requires its checkpoint/artifact) removes `depends` and lets the entry start prematurely or fail/train on missing artifacts.
   - **Scenario B:** `stage_of(i)` is `"-".join(i.split("-")[:2])`. For 2-part IDs (`s4-smoke`, `s4-gate`), `stage_of` returns the full ID so `stage_of("s4-smoke") != stage_of("s4-gate")`, completely bypassing the same-stage protection. For 4-part IDs with a 2-token campaign prefix (`r9-v3-s4-smoke`, `r9-v3-s5-smoke`), `stage_of` returns `"r9-v3"` for both and refuses valid edits.
   - **Minimal fix:** Require `allow_dependency_status` to include failure/non-PASS states (or explicitly allow order-only semantics) and `not e.get("requires_artifacts")` referencing `d`; compute stage prefix with a pattern matching the actual queue ID scheme (e.g., dropping only the trailing role segment `-smoke`/`-gate`/`-train` or requiring an explicit stage field).

7. **[HIGH] Part C — `v3/readout_check.py: token_identity()`, `_tokens()` (rejects improved models when `ref` abstained; passes 0-scored-token runs; ignores `reference` records and `"j"`)**
   - **Scenario A:** `unverifiable = [f for f in files if files[f] == "ok" and rfiles.get(f) != "ok"]`. If the baseline `--ref` model failed to align even 1 panel sentence (`abstained_*`), every candidate model that improves synthesis and aligns that sentence fails `readout_check.py` with `FAILED`.
   - **Scenario B:** `_tokens()` adds every `rec == "token"` record to `inv` regardless of `t.get("status")`. If a scorer bug emits `rec == "file", status == "ok"` for all files and `rec == "token", status == "unmapped"` (no scores) for all tokens, `inv` matches `rinv`, `abstained(d)` is `{}`, and `readout_check.py` exits `0` (`COMPLETE`) on an evaluation with zero scored tokens.
   - **Scenario C:** `_tokens()` skips `role == "reference"` and never checks `"j"`, so a truncated/missing reference export passes `readout_check.py` and then triggers Bug #2 in `xz_table.py`.
   - **Minimal fix:** For `unverifiable`, verify token inventory against a panel/text ground truth (or `role == "reference"` tokens) rather than requiring `ref` to have zero abstentions; require scored-token presence (or report unscored token counts alongside `abstained`); validate `role == "reference"` presence and `"j"` uniqueness per file in current-schema exports.

8. **[HIGH] Part D — `v3/budget_guard.py: hours()`, `main()` (double-charging stale `RUNNING` peer jobs, fail-open on missing/bad `snapshot_at.txt`, crash on naive/bad timestamps, stale `started_at`)**
   - **Scenario A (stranding valid work):** Peer snapshot is 2h stale and contains a `RUNNING` entry (`started_at` set, `finished_at` absent). `hours()` already charges `now - started_at` (which includes those 2h), and `main()` adds `used += age` (another 2h) plus `peer_margin_h` (0.5h), charging 4.5h for 2h of elapsed time and falsely tripping the budget guard.
   - **Scenario B (overspending):** If `snapshot_at.txt` is missing (`not os.path.exists`) or corrupted (`except Exception: stale[qp] = "unreadable stamp"`), `0` stale hours are charged and `ok` remains `True`. Also, if both machines hit their gate within the 20-min sync window, the 0.5h margin cannot prevent simultaneous release of two multi-hour stages.
   - **Scenario C (crash / overcharge):** Timestamp parsing in `hours()` is outside `try/except`: any naive ISO timestamp (mixing with UTC-aware `now`), Python 3.10 `"Z"` suffix, or malformed date crashes `budget_guard.py` with exit 1 and no JSON written. Any non-`RUNNING` entry that retained a `started_at` without `finished_at` (e.g., from a crashed v1 worker) is billed `now - started_at` forever.
   - **Minimal fix:** For peer queues, parse `snapshot_at` first and use `t_ref = snap_time` (not `now`) as the end time for `RUNNING` entries in `hours()`, then charge `max(0, now - snap_time)` once (failing closed if `snapshot_at.txt` is missing or unreadable on a peer queue); only use `now` as `t1` when `e.get("status") == "RUNNING"`; wrap timestamp parsing and normalize naive timestamps to UTC (or fail closed).

9. **[HIGH] Part D — `v3/audit_ledger.py: check()`, `evidence_problems()` (rev-bound tests not auto-loaded; `stage_includes` bypasses `stage_revision` check)**
   - **Scenario A:** Line 205 auto-loads `kind == "tests"` only when `not spec.get("revision") and not spec.get("on_demand")`. When releasing a stage with `stage_rev = "rev5"`, test evidence bound to `"rev5"` is NOT auto-loaded unless manually duplicated into `stage_evidence` or `execution_evidence`. A finding verified on `rev5` with only `regression_tests` will fail its gate because its test ID is never loaded into `passed` (or failing tests in `rev5`'s suite go unchecked).
   - **Scenario B:** `check()` checks `stage_revision.get(b) != name` only for direct entries in `f["blocks"]`, ignoring stages that transitively include `b` via `stage_includes`. A composite stage on `final` that includes a `rev5` stage passes `check()` and then fails at gate time (or silently accepts a `rev5`-only verification if its evidence lacks `revision`).
   - **Minimal fix:** Auto-load `kind == "tests"` when `spec.get("revision") in (None, stage_rev)` and `not spec.get("on_demand")`; in `check()`, check `stage_revision` for every stage `s` where `blocks_stage(ledger, f, s)` is true (or disallow `stage_includes` across different revisions).

10. **[MEDIUM] Part C — `acq/xz/xz_table.py: coverage()` (`hits` vs `len(model)` mismatch can yield bounds > 1.0)**
    - **Scenario:** `hits` sums `by_item` (a list of every matching token record), whereas `len(model)` is the size of the `set` of `(filename, j)` tuples. If any token lacks `"j"` or a file has duplicate `(filename, j)` records, `len(scored) > len(model)` and `(hits + missing) / expected` exceeds `1.0`.
    - **Minimal fix:** Compute `hits` from a `{pos: judged}` map (erroring on duplicate `(filename, j)` or missing `"j"` when `real` is present).

---

### 2. Review of Fixes in Parts A and E

11. **[HIGH] Part A — `scripts/queue_worker.py: run_command()` (pre-command `active_scopes` not fail-closed)**
    - **Verdict on fix:** Post-command `active_scopes` and `main()` pre-claim `active_scopes` are fail-closed, and `SCOPE_NOT_EMPTY` prevents a `PASS` on surviving stragglers. **Regression/gap:** The newly added pre-command conflict check `if scope in active_scopes(scope):` (line 353) is NOT wrapped in `try/except`.
    - **Scenario:** If `systemctl --user` transiently fails or times out right after the worker marks an entry `RUNNING`, `active_scopes(scope)` raises an unhandled exception before `_run_command` runs, crashing the worker or stranding the `RUNNING` lease instead of returning `(125, "SCOPE_UNKNOWN")`.
    - **Minimal fix:** Wrap line 353 in `try/except Exception as exc:`, log to `output`, append to `run_command.left`, and return `(125, "SCOPE_UNKNOWN")`.

12. **[HIGH] Part A — `experiments/r9/qlive.py: death_evidence()`, `alive_reasons()` (empty lane fallback falsely declares live systemd job dead; stale/missing runtime files defeat fail-closed)**
    - **Verdict on fix:** `lane_scopes(..., supervised=True)` properly fails closed when `systemctl --user` fails and uses the matching `lane_token` digest. **Regressions/gaps:**
      1. `death_evidence()` line 119 falls back to `lane = ""` instead of `os.path.basename(os.path.normpath(runtime))` (unlike `alive_reasons()` line 56). If `recs` lacks a valid `"lane"` string, `lane_token("")` (`e3b0c44298fc`) queries a non-existent scope pattern, gets `[]`, and declares a live systemd-supervised job dead.
      2. If both `last_job.json` and `heartbeat.json` are missing/corrupt while `systemctl --user` is unreachable, `supervised` evaluates to `False`, so `alive_reasons()` fails OPEN (`[]`).
      3. `any(r.get("job_scope") == "systemd" for r in recs)` remains `True` if a lane switches from `--job-scope systemd` to `none` until a new job overwrites `last_job.json`, permanently blocking recovery if no user manager exists.
    - **Minimal fix:** Use the same `os.path.basename(os.path.normpath(runtime))` fallback in `death_evidence()` (and prefer `r.get("lane_token")` when recorded); read `job_scope` from the newest valid record (or pass `--job-scope` explicitly to `qrecover.py`).

13. **[HIGH] Part E — `upbn/acquire3.py: atomic_extension_problems()` (falsely rejects valid runs if parent vocabulary contains an excluded segment)**
    - **Verdict on fix:** The unified check properly verifies resume/flag parity and `set(stored) <= set(donor_keys) <= vocab_keys`. **Regression:** Replacing the old check on `donor_keys` with `held = [k for k in vocab_keys if base_key(k).replace("ː", "") in excluded]` checks the *entire* vocabulary, including pre-existing rows from the parent checkpoint.
    - **Scenario:** Any experiment that excludes a segment already present in the multilingual parent's vocabulary (e.g., holding out a segment from Kabyle donor data that existed in another parent language) passes with `--atomic-add-donor-segments` OFF, but crashes with `SystemExit` when `--atomic-add-donor-segments` is ON, even though `donor_keys` contains zero excluded segments.
    - **Minimal fix:** Check `excluded` against `set(donor_keys) | set(stored or ())` (the donor/added segments), not the pre-existing parent `vocab_keys`—unless the scientific requirement truly forbids any excluded segment from existing even in the frozen parent vocab (in which case it should also fail when `flag` is `False`).

14. **[HIGH] Part E — `upbn/acquire3.py: main()` (unconditional `atomic_vocab` and `donor_raw` access regressions)**
    - **Verdict on fix:** Checking teacher/student `atomic_vocab` unconditionally catches silent ID misalignment on resumed runs. **Regressions:**
      1. Line 476 (`list(t_enc.cfg.atomic_vocab) != list(enc.cfg.atomic_vocab)`) now runs on *non-atomic* anchored arms too; if `cfg.atomic_vocab` is `None` on non-atomic arms, `list(None)` crashes with `TypeError`.
      2. Line 448 (`donor_keys = enc.atomic_keys_of([r["ipa"] for r in donor_raw])`) now runs even when `--atomic-add-donor-segments` is OFF (and before the `donor_share <= 0` check), crashing if `donor_raw` is `None` or lacks `"ipa"` on a replay-only `atomic_fixed` run.
    - **Minimal fix:** Use `list(t_enc.cfg.atomic_vocab or ()) != list(enc.cfg.atomic_vocab or ())`; only compute `donor_keys` when `a.atomic_add_donor_segments` is `True` (since `atomic_extension_problems` returns immediately when `not flag`).

15. **[HIGH] Part E — `upbn/encoder.py: add_segments()` (does not protect a shared `cfg` object despite comment)**
    - **Verdict on fix:** Eliminating RNG draws via `torch.cat` + `_weight`, rejecting stressed keys, and skipping empty bases in `atomic_keys_of` all work as claimed. **Broken fix:** `vocab = list(self.cfg.atomic_vocab); ...; self.cfg.atomic_vocab = vocab` still mutates the attribute on `self.cfg` itself.
    - **Scenario:** If two encoders share the same `cfg` instance (the exact scenario cited in the comment), `enc.add_segments(...)` rebinds `self.cfg.atomic_vocab` for *both* encoders, causing `t_enc.cfg.atomic_vocab` to silently match `enc.cfg.atomic_vocab` while `t_enc.seg_to_id` and `t_enc.atomic.weight` remain unextended—defeating the teacher/student agreement check in `acquire3.py`.
    - **Minimal fix:** Replace `self.cfg` with a copy (`dataclasses.replace(self.cfg, atomic_vocab=vocab)` or `copy.copy(self.cfg)`).

16. **[MEDIUM] Part A — `experiments/r9/qrecover.py` (`--dry-run` hides exit code 5; unguarded directory `fsync`)**
    - **Verdict on fix:** Adding `fsync` on file + dir and exiting `5` when unresolved `RUNNING` entries remain prevents `start_worker.sh` from launching into a wedged lease. **Gaps:**
      1. `if not dry and any(...)` exits `0` in `--dry-run` even when unresolved `RUNNING` entries exist, so dry-run scripts cannot distinguish clean recovery from human-action-required.
      2. `os.fsync(dfd)` runs after `os.replace()` without catching `OSError` (`EINVAL` on some FUSE/network filesystems), which would abort with exit 1 before printing the report or returning `4`/`5`.
    - **Minimal fix:** Track whether any entry would remain `RUNNING` (unresolved) in both dry and real runs and exit `5` consistently; ignore `errno.EINVAL`/`EBADF` on `os.fsync(dfd)`.

17. **[MEDIUM] Part A — `experiments/r9/qretry.py` (`--override-verdict` arg parsing bug; `FAILED` + `taxonomy=None` still auto-retryable)**
    - **Verdict on fix:** Blocks retrying `FAIL` or `BLOCKED` entries that carry `taxonomy="TECHNICAL_FAILURE"`, and blocks `FAILED` entries with a non-technical taxonomy. **Gaps:**
      1. `qretry.py q.json "reason" --override-verdict` with no following argument crashes with `IndexError`; `qretry.py q.json "reason" --override-verdict entry_id` silently consumes `entry_id` as the override reason and leaves `ids` empty!
      2. `(e["status"] == "FAILED" and e.get("taxonomy") in (None, "TECHNICAL_FAILURE"))` still allows retrying any `FAILED` entry that omitted `taxonomy` (e.g., v1 worker or any gate/preflight failure path that didn't record `taxonomy`). The `"FAILED"` in the second `or` branch is redundant.
      3. `reason` (`sys.argv[2]`) is not checked with `.strip()`, unlike `override`.
    - **Minimal fix:** Require `len(rest) >= 3` when `--override-verdict` is given (and check `ids` is non-empty and `reason.strip()`); verify all non-technical `FAILED` paths in `queue_worker.py` populate `taxonomy`, or require `--override-verdict` when `taxonomy is None`.

18. **[MEDIUM] Part A — `experiments/r9/qrelease.py` (600s replay window & rigid timestamp parser)**
    - **Verdict on fix:** Blocks replaying stale gate files (>10 min old). **Gaps:** Still allows re-releasing an entry re-held within 600s; rejects valid gate files if an intermediate check in the gate command takes >10 min or if any gate producer emits `+00:00`/fractional ISO-8601 seconds (`strptime` only accepts `%Y-%m-%dT%H:%M:%SZ`).
    - **Minimal fix:** Parse `generated_at` with `fromisoformat` (normalizing trailing `Z` to `+00:00`) and record consumed gate SHA-256s in the queue or release history to prevent within-window replay.

19. **[MEDIUM] Part D — `v3/revision_equivalence.py: verdict()`, `main()` (hardcoded `"twin"` check, unverified `SOURCES.sha256` binding, basename collision, config-diff mismatch)**
    - **Scenario:**
      1. Line 32 (`if "twin" in t or k in t`) allows non-`"twin"` telemetry lines to omit declared new fields completely, and rejects revisions whose new field isn't logged on `"twin"` lines.
      2. `sources_digest = d(src_b)` stamps `SOURCES_B.sha256`'s hash onto the verdict (which `audit_ledger.py` trusts) without ever checking that `cfg_b["sources"]` matches the file hashes listed in `src_b` (or `cfg_a["sources"]` matches `src_a`), nor that `COMPARE_STEP.json` actually compared `RUN_A_TRAIN` and `RUN_B_TRAIN`.
      3. `compares` is keyed by `os.path.basename(p)`, silently dropping earlier files if two paths share a basename.
      4. Docstring says "configuration apart from the named keys", yet line 36 fails on *any* `ck.get("config_differences")`.
    - **Minimal fix:** Check `k in t and t[k] == neutral` on every telemetry line (or on a declared line predicate/record type); verify `cfg_a["sources"]` and `cfg_b["sources"]` against the parsed `src_a`/`src_b` manifests; key `compares` by full path (or index) and check they reference `a` and `b`.

20. **[LOW] Part A — `experiments/r9/qdryrun.py: may_start()` (fix is sound; minor edge cases)**
    - **Verdict on fix:** Correctly allows a `RUNNING` producer with matching (or unset) `run_id` to satisfy a pinned requirement while its `result_sha256` is not yet computed. Minor note: the pinned branch still returns early without checking `artifact_state` (pre-existing), and `e.get("run_id") is None` optimistically returns `True`.

---

### 3. Test-Driven Hacks, Implied Test Blind Spots, and Cross-Tool Inconsistencies

**Fixes that look shaped to pass a unit test rather than the requirement:**
- `v3/revision_equivalence.py:32` (`if "twin" in t or k in t`): hardcoded for rev 4's telemetry shape instead of enforcing the stated "every line" invariant.
- `upbn/encoder.py:229` (`vocab = list(self.cfg.atomic_vocab); ...; self.cfg.atomic_vocab = vocab`): passes a test that checks list identity (`old_list is not enc.cfg.atomic_vocab`) or shallow-copied configs, while still mutating a shared `cfg` object.
- `v3/budget_guard.py:87–90`: dead line 87 + conditional `if authorisation and "ceiling_h" in authorisation and unreadable: ok = False` bolted on to satisfy a new extended-budget test while preserving fail-open behavior for the base case and corrupt ceiling files.
- `ops/qundepend.py:19` (`"-".join(i.split("-")[:2])`): matches one queue's ID format instead of checking actual order-only fields (`allow_dependency_status`, `requires_artifacts`).
- `acq/xz/xz_table.py:72` (`if not real and not model:`): passes a "legacy export with no `j` -> `None`" test while missing "current export with `j` on model but no `real` -> fake 100% coverage".

**Test blind spots implied by the code:**
- `qsave_final_only.py`: never tested on compound shell commands (`&&`, `;`, `| tee`) or `--steps=` / `--save-every=` forms.
- `xz_table.py`: never tested with (a) `real` absent, (b) `real` missing a sentence that only one of the two compared systems scored, or (c) checking that FA sensitivity `[0]` is worse (larger) than `[1]`.
- `readout_check.py`: never tested with (a) `ref` having an abstained file that the candidate aligned, (b) files marked `ok` whose tokens all have `status != "ok"`, or (c) blank lines in `kab_tokens.jsonl` (which `xz_table.py` accepts and `readout_check.py` crashes on).
- `budget_guard.py`: never tested with (a) a stale peer snapshot containing a `RUNNING` job (double-charge), (b) corrupt `budget_ceiling.json` + unreadable peer queue, (c) missing/corrupt `snapshot_at.txt`, or (d) naive timestamps.
- `audit_ledger.py`: never tested with (a) `where == "repo"` tests on a later revision, (b) `kind == "tests"` with `revision` set when not repeated in `stage_evidence`, or (c) `stage_includes` spanning revisions.
- `acquire3.py`: never tested with (a) an excluded segment that already exists in the parent's vocab, (b) a non-atomic anchored arm where `atomic_vocab` is `None`, or (c) replay-only `atomic_fixed` with flag OFF and empty/None `donor_raw`.
- `queue_worker.py` / `qlive.py`: never tested with `active_scopes` failing on the *pre-command* check, or `death_evidence` when `lane` is absent from runtime JSON.

**Cross-tool inconsistencies:**
- **`qlive.py` `alive_reasons` vs `death_evidence`**: different `lane` fallbacks (`basename(runtime)` vs `""`).
- **`queue_worker.py` vs `qlive.py`**: `last_job.json` writes `"lane_token"`, `heartbeat.json` omits it, and `qlive.py` ignores `"lane_token"` and recomputes from `"lane"`. Also, cutover from old `upb*-{sanitized_lane}-*` scopes to `upb*-{lane_token}-*` will miss any live pre-deployment CPU scope (and `qlive.py` will miss pre-deployment GPU scopes too).
- **`xz_table.py` vs `readout_check.py`**: `xz_table.py` depends on `role == "reference"` and `"j"` for coverage/bounds, which `readout_check.py` skips completely; `readout_check.py` fails on blank lines and on `ref`-only abstentions while `xz_table.py` tolerates both; `readout_check.py` omits `ref` from `kab_files_not_scored`.
- **`audit_ledger.py` vs `revision_equivalence.py`**: `audit_ledger.py` trusts `revision_equivalence.py`'s `sources_digest`, which is never cross-checked against `cfg_b["sources"]`; `audit_ledger.py` checks `rev`-bound repo tests against `final_revision`'s commit/tree.
- **`qrecover.py` vs `start_worker.sh`**: new exit code `5` (unresolved `RUNNING`) is emitted only in non-dry mode; shell loops must explicitly handle `0`, `4`, and `5` differently (not just `!= 0` or `== 4`).
- **`qrelease.py` vs `budget_guard.py`**: `qrelease.py` uses strict `strptime("%Y-%m-%dT%H:%M:%SZ")` while `budget_guard.py` uses `fromisoformat` (which breaks on `Z` in Python 3.10 and on naive-vs-aware subtraction).
- **`ops/qundepend.py` & `ops/qsave_final_only.py` vs `qrecover.py`**: `qrecover.py` fsyncs the parent directory after `os.replace`; both live queue editors omit directory fsync.

---

### 4. Ranked Action List

**Must fix BEFORE the morning readout is trusted:**
1. **`acq/xz/xz_table.py` (#1, #2, #10):** Fix the inverted FA sensitivity label/order; return `None` when `not real`; report `role == "reference"` file abstentions; compute paired sensitivity over a single shared expected universe `U` so A and B use identical denominators; deduplicate `hits` by `(filename, j)`.
2. **`v3/readout_check.py` (#7):** Fix `unverifiable` so an abstention in `ref` doesn't fail better candidates; verify that `ok` files actually have scored (`status == "ok"`) tokens; validate `role == "reference"` records and `"j"` positions so `xz_table.py` coverage cannot silently degrade.
3. **Check live queues edited tonight by `ops/qsave_final_only.py` and `ops/qundepend.py` (#3, #6):** Inspect the live queue JSONs (and `.before_*` backups) immediately to verify no compound training command got `--no-initial-save` appended to a trailing command (`&&`, `|`, `;`), and no genuine cross-stage PASS/artifact dependency was stripped.

**Must fix BEFORE any deployment (including before rev 5 training or worker rollout):**
4. **`v3/budget_guard.py` (#4, #8):** Fail closed on ANY unreadable peer queue, missing/corrupt `snapshot_at.txt`, and corrupt `budget_ceiling.json`; stop double-charging stale `RUNNING` peer entries; guard timestamp parsing and only bill `now - started_at` for `status == "RUNNING"`.
5. **`v3/audit_ledger.py` (#5, #9):** Check `where == "repo"` test evidence against `revisions[rev]` (not `final`); auto-load `kind == "tests"` matching `stage_rev`; enforce `stage_revision` across `stage_includes`.
6. **`upbn/acquire3.py` & `upbn/encoder.py` (#13, #14, #15):** Scope the `excluded` check in `atomic_extension_problems` to `donor_keys | stored` (not parent vocab); guard `atomic_vocab or ()` for non-atomic anchored runs; compute `donor_keys` only when `a.atomic_add_donor_segments` is `True`; copy `self.cfg` (not just the list) in `add_segments()`.
7. **`scripts/queue_worker.py` & `experiments/r9/qlive.py` (#11, #12):** Wrap pre-command `active_scopes(scope)` in `try/except` in `run_command()`; fix `lane = ""` fallback in `death_evidence()`; ensure no pre-deployment scopes are still running during cutover to `lane_token` naming.
8. **`v3/revision_equivalence.py` (#19):** Remove the `"twin"` hack; verify `cfg_a/b["sources"]` match `SOURCES_A/B.sha256` and `compares` match the two runs; fix basename collisions.
9. **`experiments/r9/qrecover.py`, `qretry.py`, `qrelease.py` (#16, #17, #18):** Emit exit 5 in `--dry-run` too (and verify `start_worker.sh` handles exit 5); fix `--override-verdict` arg parsing and empty-`reason` check; harden `qrelease.py` timestamp parsing.

**Acceptable as-is (low priority / cleanup later):**
- `experiments/r9/qdryrun.py` (#20): `RUNNING` producer pin handling is acceptable.
- `upbn/encoder.py: atomic_keys_of` empty-base skip, stressed-key rejection, and RNG-free `torch.cat` growth (moving from private `_weight` to `nn.Embedding.from_pretrained` and dropping redundant `.clone()` can wait).
- Parent-directory `fsync` in `ops/qundepend.py` / `ops/qsave_final_only.py`, blank-line handling and `kab_files_not_scored` for `ref` in `readout_check.py`, and the legacy error-count formatting bug in `readout_check.py`.
