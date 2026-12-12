# Manual cleanup of machine 2, 2026-12-12 08:45-08:52 UTC (owner's authorisation of that day)

Procedure: `../../manual/build_allowlist.py` (read-only: individual files, each verified) then
`../../manual/remove_allowlist.py --execute` on the idle machine (no running queue entry, no GPU process).

**Removed: 87 files, 242.0 GiB allocated (259,812,429,824 bytes). Free space measured before 442.7 GiB, after
684.6 GiB.** No file was skipped at execution, no error.

| group | files | GiB |
|---|---|---|
| smoke payloads of the R9 validation, step 6 or earlier (`R9-V2-SMOKE*`, 9 December) | 21 | 86.6 |
| AFR7 line (`recipe_africa`): intermediates and optimizers of ended runs | 23 | 54.2 |
| language-embedding experiments | 15 | 35.3 |
| Mixed line (`v3_060`): intermediates that are not hardlinked milestones | 13 | 30.6 |
| G2P micro-training: run intermediates that are not milestones | 10 | 23.5 |
| Xhosa / Shona pilot dry runs, diagnostics: optimizers | 5 | 11.8 |

Kept, in every run: the last checkpoint, best, exported models, every hardlinked or documented milestone (published
AFR7 a6@11000 with its optimizer, every lineage boundary), every file named by a record outside its run, all logs,
configurations, results and verdicts (the smoke runs keep `results.json`, `resume_check.json`, `provenance.json`,
logs). Left alone although the manifest called them removable (27 files, `skipped.tsv`): everything under a
`moved_aside`, `milestones`, `candidates` or `frozen` directory.

Per-file checks before a file entered the list: ordinary single-name file, unchanged since the retention manifest
(device, inode, size, modification time), checkpoint / optimizer payload by name and archive signature, its run's last
checkpoint present, named by no pending, running or held queue entry, and by none of the 72 large records the
retention manifest had not read (searched for this purpose).

Files: `allowlist.tsv` (group, reason, path, bytes, allocated, device, inode, mtime), `allowlist.sha256`,
`removal_manifest.jsonl` (sha256 of every removed file, written before its removal), `skipped.tsv`.
Regeneration of a smoke payload: rerun of the smoke entry of the same name (queue record `campaign_20261209_dgx2r9t`).
