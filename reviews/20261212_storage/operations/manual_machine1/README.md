# Manual cleanup of machine 1, 2026-12-12 09:31-09:40 UTC (after its lane emptied)

Same procedure as machine 2 (`../../manual/build_allowlist.py`, `remove_allowlist.py`), on the idle machine.

**Removed: 127 files, 388.3 GiB allocated (416,913,379,328 bytes). Free space measured before 238.0 GiB, after
626.3 GiB.** No file skipped at execution, no error.

| group | files | GiB |
|---|---|---|
| smoke payloads of the R9 validation, step 6 or earlier (`R9-V2-SMOKE*`, 9 December) | 54 | 215.2 |
| EU14 line (`recipe_eu`): intermediates and optimizers of ended runs | 28 | 65.9 |
| pilots of 20 November (four pilots and one smoke) | 27 | 63.5 |
| Mixed line (`v3_060`): intermediates that are not hardlinked milestones | 14 | 33.0 |
| language-embedding experiments | 3 | 7.1 |
| first UPB-native smokes | 1 | 3.5 |

Kept in every run: the last checkpoint, best, exported models, every hardlinked or documented milestone (published
EU14 s9@15000 with its optimizer, every lineage boundary), every file named by a record outside its run, logs,
configurations, results, verdicts. Left alone although removable by the manifest (28 files, `skipped.tsv`):
everything under `moved_aside` or `milestones`.

The retention manifest behind the list read every record (none unreadable). The old queue entries that name the EU14
data tree are terminal entries of the persistent queue (4-6 December); none is pending, running or held and none
names a listed file. They were not edited.

Files: `allowlist.tsv`, `allowlist.sha256`, `removal_manifest.jsonl` (sha256 of every removed file, written before
its removal), `skipped.tsv`.
