### (A) Round-3 Changes — Status

1. **Stub rule from the largest checkpoint of the run (`family_manifest.py:decide`) — CLOSED.**  
   `floor = 0.9 * max((f["bytes"] for f in cks), default=0)` and `full = [f for f in cks if f["bytes"] > 0 and f["bytes"] >= floor]` prevent 0-byte, 4 KB, or 60% partial writes from becoming `last`, `newest`, or the run's anchor; stubs are kept as `KEEP:unknown`. Size growth or shrinkage >10% across steps also fails safe (older/smaller checkpoints are kept as `unknown`).

2. **`best.json` / `results.json` and non-trainer files under `logs/` are references (`family_manifest.py:own_record`) — CLOSED.**  
   `own_record` only ignores the trainer's explicit `OWN_FILES` directly in `run_dir` and `TRAIN_LOG` in `run_dir/logs`. `best.json`, `results.json`, and non-trainer `logs/*` files now retain the checkpoints they name. (See Finding 4 below for a minor bare-filename caveat.)

3. **Policy and tree/run-directory matching (`config/storage_policy.json`, `lifecycle.py:tree_in_use`, `lifecycle.py:_dir_tail` / `named_live`) — NOT CLOSED.**  
   - Policy protection of `~/fable-upb-staging/regression/upb_native_r9/*` and `~/fable-upb-staging/gap_cycle_*` is **closed**.
   - `tree_in_use` and `_dir_tail` both fail on concrete, realistic layouts used in this repo (Findings 1 and 2 below).

4. **Journal failure handling and single pre-pass read (`lifecycle.py:prune_manifest`) — CLOSED.**  
   The `_UNSET` sentinel keeps `live_text` and `is_open` cached across the pre-pass even when they fail closed (`None`), while re-reading around every hash during `--execute`. `log("removing")` fsyncs before `os.unlink`, `gone` prevents misreporting post-unlink failures, and an unwriteable journal sets `report["journal_failed"]`, breaks out of the loop, skips `log("end")`, and returns the report. (See Finding 3 below for a minor CLI observability gap.)

5. **Listing names, printing everything, linked directories not walked (`family_manifest.py:references`, `main`) — CLOSED.**  
   `INVENTORY_NAME` only matches specific audit filenames and `INVENTORY_DIR` matches `/storage_audit_\d+(/|$)`; generic names are no longer excluded. `linked_directories_not_walked` is recorded in the manifest and printed line by line alongside `too_large`, `inventories`, and `milestones_without_a_file`.

---

### (B) Findings (including new defects introduced in round 3)

1. **[BLOCKER] `tree_in_use` misses `$STAGE/<family>` and `cwd`-split references for families one level under `$STAGE`**  
   - **Location:** `tools/storage/lifecycle.py` (`tree_in_use`)  
   - **Scenario:** Three historical trees in `config/storage_policy.json` sit directly under `$STAGE` (`~/fable-upb-staging/weekend`, `~/fable-upb-staging/checkpoints`, `~/fable-upb-staging/regression`), as does `gap_cycle_*`. For `root = "/home/u/fable-upb-staging/weekend/"`, `tree_in_use` checks `"/home/u/fable-upb-staging/weekend"`, `"~/fable-upb-staging/weekend"`, and `parts[-2:]` = `"fable-upb-staging/weekend"`. A non-`PASS` queue entry such as `{"status": "HELD", "command": "python eval.py --run-dir $STAGE/weekend/r2/run"}` or `{"cwd": "/home/u/fable-upb-staging", "command": "python eval.py weekend/r2/run"}` does not contain `"fable-upb-staging/weekend"`, so `tree_in_use` returns `False` and sibling runs in `weekend` are pruned. This already happens in `tests/test_prune_manifest.py` (`live_run_dir` with `$STAGE/fam/a/run/`): `tree_in_use` returns `False` and run `b` inside `fam` is deleted.

2. **[BLOCKER — NEW in round 3] `_dir_tail` demands 3 components for `.../<name>/run`, missing two-component `<name>/run` references**  
   - **Location:** `tools/storage/lifecycle.py` (`_dir_tail`, called by `named_live`)  
   - **Scenario:** Round 3 introduced `_dir_tail(parts)` with `parts[-3:] if len(parts) >= 3 and parts[-1] in _GENERIC else parts[-2:]` — an off-by-one copied from file `_tail`. For `path = "/home/u/frankenstein-lab/phon/recipe_africa/a6/run/checkpoint_00001000.pt"` (under historical family `~/frankenstein-lab/phon`), `parts[:-1]` ends in `"run"` (generic), so `_dir_tail` returns `"recipe_africa/a6/run"` instead of `"a6/run"`. A live queue entry `{"status": "FAILED", "command": "python eval.py --run-dir $AFR/a6/run"}` (or relative `--run-dir a6/run` from a sub-`cwd`) fails `tree_in_use` (`frankenstein-lab/phon`), fails `_tail` (`a6/run/checkpoint_00001000.pt`), and fails `_dir_tail` (`recipe_africa/a6/run`), leaving `a6/run/checkpoint_00001000.pt` eligible for deletion. In `tests/test_prune_manifest.py`, `live_two_components` passed only because it wrote 3 components (`$STAGE/fam/a/run`).

3. **[MINOR — NEW in round 3] CLI hides `journal_failed` on stdout and exits `0`**  
   - **Location:** `tools/storage/lifecycle.py` (`cmd == "prune-manifest"`)  
   - **Scenario:** If the journal fails after 2 of 100 files, `prune_manifest` returns `rep` with `rep["journal_failed"]` set and the remaining 97 files in neither `removed` nor `skipped`, but the CLI prints a summary JSON omitting `journal_failed` and exits `0`. An operator reading stdout can mistake a halted partial run for a clean completion.

4. **[MINOR] Run-local `best.json` / `results.json` storing a bare checkpoint filename is not matched**  
   - **Location:** `tools/storage/family_manifest.py` (`references`, `if "/" in m:`)  
   - **Scenario:** A `best.json` or `results.json` inside `a/run/` containing `{"best": "checkpoint_00001000.pt"}` (no `/` or `./`) is skipped by `if "/" in m:`, whereas `"./checkpoint_00001000.pt"` is resolved against `a/run/` and kept. (Separately, `OWN_FILES` / `TRAIN_LOG` regex `train[A-Za-z0-9_.\-]*\.log` would ignore an evaluation log named `train_eval.log` inside `run_dir` or `run_dir/logs`.)

---

### (C) Verdict

**NO-GO** for the first `--execute` (even limited to `intermediate` and `optimizer_intermediate` on historical families), because Findings 1 and 2 break the live-queue guard on the exact `$STAGE/<family>` (`weekend`, `checkpoints`, `regression`) and `<name>/run` (`phon/.../<run>/run`) layouts of the historical trees in scope. Both fixes are small and local.

**Exact changes required for GO:**
1. **`lifecycle.py:_dir_tail`**: Only take 3 components when *both* `parts[-1]` and `parts[-2]` are in `_GENERIC`; otherwise take 2 (`parts[-2:]`), so `.../recipe_africa/a6/run` yields `"a6/run"` and `.../runs/W2-foo` yields `"runs/W2-foo"`.
2. **`lifecycle.py:tree_in_use`**: In addition to the existing forms, match the tree's final component `last = parts[-1]`:
   - Always match `r"\$\{?[A-Za-z_][A-Za-z0-9_]*\}?/" + re.escape(last) + r"(?![A-Za-z0-9_.\-])"` (catches `$STAGE/weekend`, `$STAGE/checkpoints`, `${STAGE}/gap_cycle_3`).
   - When `last not in _GENERIC`, also match path-delimited `last` (`r"(?:(?<![A-Za-z0-9_.\-])" + re.escape(last) + r"/|/" + re.escape(last) + r"(?![A-Za-z0-9_.\-]))"`) so `cwd`-split `weekend/r2/run` and `/.../weekend` match without false-matching prose or `weekend_old` / `weekend2`.
3. **`tests/test_prune_manifest.py`**: Add tests covering `$STAGE/<single-component-tree>/...` (both non-generic like `weekend` and generic like `checkpoints`), `cwd`-split tree paths, and true two-component `<name>/run` (`$AFR/a6/run`) matching `named_live`; update `live_run_dir*` cases if they intend to isolate `named_live` from `tree_in_use`.
4. *(Recommended, not blocking)* **`lifecycle.py` CLI (`prune-manifest`)**: Include `"journal_failed"` in the stdout JSON summary when present and exit non-zero on journal failure.

**Residual risk for the owner (once the fixes above land):**
Dependencies recorded only on the other machine, inside non-text/over-64 MB files, inside unwalked symlinked directories (printed by `family_manifest.py`), by run-and-step notation without a path (`s4@7000`), or as a bare filename without `/` inside a run-local `best.json` will not be auto-detected and rely on the milestone file plus your review of the dry-run output against each family's training record. Because `prune-manifest` does not share a lock with the queue runner, a job submitted in the instant between the final post-hash queue read and `unlink` cannot be prevented by software, so execute only while queue submission for those trees is paused. A partial checkpoint write exceeding 90% of the run's largest checkpoint could still be treated as whole (and therefore `last`), though PyTorch's zip layout makes a truncated save at >90% uncommon for weeks-old historical runs. Finally, `prune-manifest --execute` is irreversible (`unlink`), so verify the printed `linked_directories_not_walked`, `too_large`, and `milestones_without_a_file` lists before signing `expected_set_sha256`.
