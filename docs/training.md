# Training and incremental acquisition

- **Parents**: `upbn/train.py`, 8,000 steps, one per arm (`W2-HYBRID`, `W2-FLAT`, `W2-SHUF`, atomic; `W2T-FLAT` with
  trimmed targets). A parent is immutable.
- **Acquisition**: `upbn/acquire3.py` (revision 3, the corrected trainer: fixed loss weight, synchronised twin
  dropout, margin on the flow term only). A 1,000-step continuation from a parent's EMA with donor rows and replay.
  Options that matter: `--exclude-donor-segments` (a held-out segment list; length is stripped, so geminates go with
  it), `--twin-pairs` and `--twin-weight` (margin between a marked phone and its plain twin; a held-out segment must
  also leave this list), `--scope`, `--freeze-modules`, anchors, history noise, voice dropouts.
- **Matched control**: the same recipe with `--donor-share 0` (replay only), same seed.
- **Revisions**: the workers run pinned copies (`v3`, `v4`, `v5` under the campaign tree, each with `SOURCES.sha256`).
  A trainer change is a new revision with its own smoke and ledger stage, never an edit of a pinned one.
- **Stages**: a training stage is released only by its gate entry (budget guard, arm-command check, ledger gate):
  `experiments/r9/night/make_*_entries.py` show the pattern.
- **Reading a run**: never from logged losses alone; free-running readouts with controls (`evaluation.md`).
- Procedure and past mistakes: `ACQUISITION_PLAYBOOK.md`. What the defects of revision 2 invalidated:
  `../reviews/20261210_neon_training_review/RECLASSIFICATION.md`.
