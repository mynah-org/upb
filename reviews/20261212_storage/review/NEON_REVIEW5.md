### (A) Round-4 Changes — Status

1. **`_dir_tail` / `named_live` (last two components; three only when both are generic)** — **CLOSED**
   - `tools/storage/lifecycle.py` (`_dir_tail`, `named_live`): correctly yields `parts[-3:]` only when both `parts[-1]` and `parts[-2]` are in `_GENERIC`, else `parts[-2:]`, matched with identifier boundaries via `_mentioned`. Covers `$AFR/a6/run`, relative `a6/run`, `$STAGE/runs/W2-foo`, and rejects longer sibling names.
2. **`tree_in_use` (tree one level under a shell variable or working directory)** — **CLOSED**
   - `tools/storage/lifecycle.py` (`tree_in_use`): matches full/resolved/`~`/last-2-component forms via `_mentioned`, always matches `$VAR/<tree>` and `${VAR}/<tree>` with a right boundary, and for non-generic tree names matches `<tree>/` or `/<tree>` with boundaries while rejecting longer names (`weekend_old`, `weekend2`) and prose (`the weekend run`).
3. **CLI visibility of `journal_failed`** — **CLOSED**
   - `tools/storage/lifecycle.py` (`prune-manifest` CLI): includes `"journal_failed"` in the printed JSON summary and returns exit code `5` on a halted run.
4. **Bare checkpoint file name in a record beside checkpoints** — **CLOSED**
   - `tools/storage/family_manifest.py` (`references`): bare matches without `/` are recorded as `os.path.join(d, m)`, keeping checkpoints referenced by bare names in sibling `best.json` / `results.json` files. (One minor over-keep inconsistency noted below.)

---

### (B) New Defects Introduced by Round-4 Corrections

1. **[MINOR] `tools/storage/family_manifest.py` (`references`, `decide`, `tail_key`) — bare file names still enter `by_tail` and can over-keep identically named runs in other directories**
   - **Scenario**: `fam1/s4/run/best.json` (or `notes/s4/run/readme.md`) contains the bare name `"checkpoint_00001000.pt"`. `references()` inserts `os.path.join(d, m)` (`.../fam1/s4/run/checkpoint_00001000.pt`) into the same `found` dict as path-with-directory mentions. `decide()` then runs `tail_key()` over every key of `refs`, adding `"s4/run/checkpoint_00001000.pt"` to `by_tail`, so `fam2/s4/run/checkpoint_00001000.pt` in another family is also marked `KEEP: referenced` — contradicting the comments ("a bare file name means a file beside the record, and nothing else" / "a bare name never matches another run").
   - **Impact**: Conservative false positive only (keeps an extra file; cannot cause unsafe deletion).

2. **[MINOR] `tests/test_prune_manifest.py` — CLI exit-code-5 path for `journal_failed` has no test**
   - **Scenario**: `test_a_journal_that_cannot_be_written_stops_the_run_and_the_report_still_says_what_went` calls `L.prune_manifest(...)` directly rather than `L.main(["prune-manifest", ...])`, leaving the new CLI summary field and `return 5` branch untested.
   - **Impact**: Low; the CLI branch is three straightforward lines and does not guard deletion safety.

---

### (C) Verdict

**GO** for a first `--execute` limited to reasons `intermediate` and `optimizer_intermediate` on the **HISTORICAL** families only, following the stated procedure (manifest generation -> dry-run inspection against each family's training record -> owner authorisation binding manifest sha256, families, reasons, count, bytes, and set sha256 -> execution on the same machine within 24 h while no queue entry works in those trees). Neither minor finding blocks execution.

**Residual risk for the owner:**
1. References recorded only on the other machine, in non-searched or unreadable (> 64 MiB) files, inside unwalked symlinked directories, or in non-path notation (`s4@7000`) are invisible to the manifest and rely on the milestone file plus your review of the dry-run list against each family's training record.
2. Because `prune-manifest` does not take the queue runner's lock, a narrow TOCTOU window remains between the post-hash queue/open-file check and `os.unlink`; executing while no jobs are being submitted or run in the historical trees mitigates it.
3. For a tree whose basename is generic (notably `~/fable-upb-staging/checkpoints`), `tree_in_use` will not match a relative path under a working directory without a `$VAR/` prefix, although `named_live` still protects any specifically named run directory.
4. Removing `optimizer_intermediate` keeps milestone/referenced weight files intact for inference or fine-tuning, but prevents exact optimizer-state resumption from non-final checkpoints.
5. If the filesystem fills completely during execution so that `OUT.json` cannot be written after a halted journal, the CLI will abort with an `OSError` before printing its summary, leaving the fsynced `.journal.jsonl` as the authoritative record of what was removed.

*Not verified*: This review was static inspection of the supplied code and tests only; test execution on the target Linux workers and inspection of the live manifests, queues, and dry-run reports were not performed.
