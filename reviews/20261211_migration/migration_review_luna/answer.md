Read-only audit completed. No files were modified.

1. **BLOCKER — publication boundary breach:** [`artifacts/.../private_mapping.json`](</Users/gabrielemastrapasqua/source/personal/upb/artifacts/campaign_20261130/italian_listening_v1/private_mapping.json>) is tracked and contains a private unblinding map, speaker identifiers, transcripts, filenames, source paths, and durations. It was added in `3f67c47` but is absent from [`HISTORY_EXCLUSIONS_20261211.json`](</Users/gabrielemastrapasqua/source/personal/upb/docs/provenance/HISTORY_EXCLUSIONS_20261211.json>). This contradicts the stated public-data boundary.

2. **HIGH — incomplete third-party attribution:** [`THIRD_PARTY.md`](</Users/gabrielemastrapasqua/source/personal/upb/THIRD_PARTY.md>) does not explicitly account for copied external evaluator source under `reviews/**/evidence/**/stit/`, which lacks an accompanying license/notice. The G2P evidence also contains CLDR-derived data and external recipe/weight attribution that is not summarized in `THIRD_PARTY.md`.

3. **HIGH — migration scripts are not portable from the standalone repository:** [`run_validation_cpu.sh`](</Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/validation/run_validation_cpu.sh>) and [`run_prep_cpu.sh`](</Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/validation/run_prep_cpu.sh>) hard-code `/home/gabriele/fable-upb-staging`, `/home/gabriele/mynah-s2s/.venv-v2`, and old deployed campaign paths. [`make_validation_entries.py`](</Users/gabrielemastrapasqua/source/personal/upb/experiments/r9/next/validation/make_validation_entries.py>) and the nightly entry generators have the same worker-path dependency. They are staged-worker wrappers, not standalone repo-root contracts.

4. **HIGH — `run_agent.sh` fallback is not equivalent:** [`tools/coordinator/run_agent.sh`](</Users/gabrielemastrapasqua/source/personal/upb/tools/coordinator/run_agent.sh>) passes only the task text to `agy`; it omits the required AGENTS/STATE/read-only prompt prefix. In write mode it skips `agy` entirely. Therefore the documented “codex then agy” fallback is only partially true.

5. **MEDIUM — coordinator locking/path defects:** `run_agent.sh` uses a stale lock with no PID liveness or age check; a killed process can block future runs indefinitely. On lock contention it attempts `rmdir "$OUT"` after creating `task.md`, so cleanup fails. Relative `TASK`/`OUT` paths also become inconsistent after the internal `cd "$ROOT"`.

6. **MEDIUM — documentation contains stale or missing migration references:** [`ACQUISITION_PLAYBOOK.md`](</Users/gabrielemastrapasqua/source/personal/upb/docs/ACQUISITION_PLAYBOOK.md>) points to missing `docs/upb/maintenance/adding-a-capability.md`; `reviews/20261111_morning/report` and `NEXT_STAGE_PLAN.md` are also missing. Several documents still describe private working guides and historical worker layouts without clearly separating them from current public instructions.

7. **MEDIUM — machine and experiment metadata remain exposed:** The repository retains absolute worker paths, queue names, host/run metadata, checkpoint hashes, and historical operational details in `EXPERIMENTS.jsonl`, `docs/history`, and review artifacts. No literal credential pattern was found in the sampled files, and no tracked audio/checkpoint/archive binaries were found in current history, but the metadata still conflicts with the stated publication restrictions.

8. **LOW — commit-map usability:** [`COMMIT_MAP_20261211.tsv`](</Users/gabrielemastrapasqua/source/personal/upb/docs/provenance/COMMIT_MAP_20261211.tsv>) contains the expected original-to-published mappings and appears structurally consistent. However, many records use abbreviated original IDs and the map has no path/subject columns, making manual provenance lookup fragile.

Three most important corrections:

1. Remove or quarantine `private_mapping.json` and update the provenance/exclusion records.
2. Inventory copied external source and data, then add the required licenses/notices or remove the copies.
3. Make migration scripts parameterized and fix `run_agent.sh` fallback, locking, cleanup, and path normalization.

## NOT VERIFIED

- Ledger rebuild: blocked because it attempts to write `AUDIT_LEDGER.json` in the read-only workspace.
- No scripts importing Torch were executed.
- No worker, GPU, queue, disk, authentication, or deployed-tree behavior was tested.
- No end-to-end migration, provider fallback, write-mode, lock-contention, or publication-clone test was run.
- No files were edited or committed.