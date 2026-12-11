# Reproducibility, checkpoint genealogy, provenance

## What is in git and what is not
- In git: code, tests, queue entry generators, every review with its prompt, readout tables and evidence exports.
- Not in git (on the workers only): datasets, audio, weights, run directories, the pinned deployed trees.
  `provenance/LOCAL_ARTIFACTS_20261211.json` lists what stayed outside at the migration, with sha256.
- `.gitignore` excludes weights, audio and archives by extension. Do not add them.

## Checkpoint genealogy (campaign R9 / R10)
```
Pocket TTS English 24-layer base
 └─ parents, 8,000 steps (upbn/train.py):  W2-HYBRID · W2-FLAT · W2-SHUF · atomic · W2T-FLAT (trimmed targets)
     └─ acquisition arms, 1,000 steps from the parent's EMA (upbn/acquire3.py):
        R10-<ARM>-A4K[-S2|-S3]   seen arm (every Kabyle segment trained)
        R10-<ARM>-XZ[-S2|-S3]    zˤ held out        R10-<ARM>-XS   sˤ held out
        replay-only controls of the same seeds; R10-ATOM-XZ-ANALOGY = derived copy with an analogical row
```
Run directories: `$R9/runs/<RUN>/train/checkpoint_<step>.pt` with `config.json` (the trainer's arguments) and a
per-checkpoint index; a peer's checkpoint is copied under `runs/FROM-PEER/` and verified against its index.
Earlier generations (Mixed23, A-series, the November campaigns): `history/` and `../EXPERIMENTS.md`.

## Provenance rules
- Parents and historical evidence are immutable. Provenance archives are never modified, reorganised or deleted.
- A derived checkpoint (EOS head, segment map, analogical row) is a NEW directory with a `derivation.json` proving
  every other tensor equal and the source's sha256 before and after.
- Every readout records the hashes of its sources; the evaluator's contract is authoritative for what was imported.
- Historical records keep their original paths (`research/upb/...`, worker paths). They are not rewritten.

## Publication (2026-12-11)
The repository is public (https://github.com/mynah-org/upb) with its history. Before the first push the whole
history was checked for credentials (none), client material (none found), and files that do not belong on a public
host. Removed from the PUBLISHED history only: generated audio (`*.wav`), small checkpoints (`*.safetensors`),
source-snapshot archives (`*.tar.gz`) and one tool log listing directories of a development machine. Everything
else is as written, including failed and withdrawn results, machine paths in scripts and logs, and the reviews.
- `provenance/HISTORY_EXCLUSIONS_20261211.json`: every removed path with its size and git blob id.
- `provenance/COMMIT_MAP_20261211.tsv`: original commit id → published id. **Records written before the migration
  (ledger, reviews, state logs) cite ORIGINAL ids**, usually abbreviated to 7 characters; look them up in the map
  (`grep ^4a88d03 docs/provenance/COMMIT_MAP_20261211.tsv`), which also gives date and subject.
- The unfiltered history is kept locally by the owner (a git bundle and the former nested checkout).
- `provenance/LOCAL_ARTIFACTS_20261211.json`: files that were never tracked and stay local.
Licences: `../LICENSE`, `../THIRD_PARTY.md`.
