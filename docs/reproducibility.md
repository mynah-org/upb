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

## Before the first push (owner decision; nothing has been pushed)
Audit of the whole history, 11,844 unique blobs (2026-12-11): no access token, no private key. Present: machine home
paths in about 3,300 files, four files with LAN addresses, one tool log that lists directories of the development
machine (`reviews/20261204_g2p_cleanroom_review/out/codex_run.log`), evidence exports with dataset transcripts,
~92 MB of history. The GitHub repository is PUBLIC and empty. Options: (a) make it private and push the full history
(recommended: keeps every commit id that the records cite); (b) keep it public and push a curated tree without
history, keeping the full history in a private remote. Rewriting history in place is not recommended: the ledger and
the reviews cite commit ids. Licences of third-party code and data in `integration/` and in evidence exports have
not been audited for redistribution.
