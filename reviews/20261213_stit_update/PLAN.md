# Controlled STIT update — candidate `8b9631f`

Status: REVIEWED and PUSHED; NOT INSTALLED. GO is still required before either worker is changed.

## Candidate and evidence

- Repository: `github.com/mynah-org/mynah-stit`; remote `main` was fast-forwarded from `fac6630` to `8b9631f`.
- The local STIT `main` branch was not reset or changed: it has one local commit outside the feature line. The remote
  fast-forward was performed with `git push origin feature/dataset-receipt:main`.
- Reviewed source and tests: `src/stit/paired.py`, `src/stit/suite.py`, `src/stit/regress.py`,
  `tests/test_paired.py`, `tests/test_gross.py`, and the paired capability/regression documentation.
- Statistical checks: repeated rows in the same unit remain bounded by `3 / n_units`; balanced candidate/baseline
  missingness is inconclusive under `missing="attempted"`; a numeric attempted bound requires a finite range containing
  all observed values; invalid ranges fail closed.
- Evidence: `555 passed, 1 skipped` in the complete STIT suite; `31 passed` in the targeted paired/gross tests; ruff
  passes on all modified source and test files. Full ruff still reports six unrelated existing E501 findings in
  `src/stit/receipt.py`, `src/stit/select.py`, `tests/test_receipt.py`, and `tests/test_select.py`.

## Worker preflight, read-only, 2026-12-13 22:06 UTC

| worker | host / architecture | free space | GPU | queue / live job | installed STIT |
|---|---|---:|---|---|---|
| `dgx` | `spark-950f` / `aarch64` | `745 GB` | NVIDIA GB10, 0% | no pending/running entry; `qlive`: no living job; keeper healthy | `fac6630` |
| `dgx2` | `edgexpert-944a` / `aarch64` | `865 GB` | NVIDIA GB10, 0% | no pending/running entry; `qlive`: no living job; keeper healthy | `fac6630` |

Historical tmux sessions exist on both workers. The preflight found no training, generation or scoring process and did
not attach to, stop, or modify any session. Re-check immediately before installation; any new queue entry or live job
blocks the update.

## Installation procedure after GO

1. Re-run `date -u`, disk, GPU, queue, `qlive`, and the exact installed revision on both workers. Require at least
   100 GB free, no `PENDING`/`RUNNING` entry, no live job, and a healthy keeper. Do not use the historical STIT tree.
2. On each worker, run the existing versioned installer only:

   `cd ~/upb && bash standalone/install_stit.sh 8b9631f`

   This clones the public STIT repository into `~/upb-runtime/stit/8b9631f` and changes only the `current` symlink;
   `fac6630` remains intact for rollback and historical scoring.
3. Smoke-test the new tree immediately after the installer's symlink switch: import `stit.paired`, assert
   `paired_version == 3`, verify the unchanged-unit and attempted-population examples, and run the installed
   `tests/test_paired.py` if the worker's existing environment provides pytest. Record command output,
   `git rev-parse HEAD`, symlink target, and clean-tree status for each worker here or in the dated handoff note.
4. If smoke verification fails, leave the old pin authoritative and restore `current` to `fac6630` with the exact
   symlink operation; do not delete either versioned tree. If it passes, update `docs/PINS.md` from `NOT INSTALLED` to
   the two verified worker pins and record `8b9631f` in every subsequent job provenance.

No training, generation, scoring, upload, permission change, or queue mutation is part of this plan. The installation
step is the explicit GO gate.

## UPB recalculation decision

No existing authoritative UPB result requires recalculation now. The old reports are pinned to their historical STIT
revision; the current UPB wrappers and suite default retain `missing="excess"`; and the inspected R1/EMA paired tables
have complete matched pairs for the reported comparisons. The new feature changes no audio, recogniser output, or
checkpoint.

Potential future work is a CPU-only, sensitivity-labelled re-read of stored paired tables that have missing values and
a declared margin. It must opt into `missing="attempted"` (and provide `value_range` for numeric metrics), retain the
old report, and never replace a historical verdict. It does not justify regenerating audio or rescoring checkpoints.
