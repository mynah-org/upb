# UPB state (compact; history in `docs/history/STATE_LOG.md`)

Last update: 2026-12-11 evening, on the development machine, lab network NOT reachable at the time of writing.

## Repository
- This repository is the canonical home of UPB from 2026-12-11, public at https://github.com/mynah-org/upb. Generated
  audio, small checkpoints, snapshot archives and one local log were left out of the published history, so commit
  ids from the first affected commit on DIFFER from the ids cited in older records (e.g. original `4a88d03` is
  `dae5a12` here): resolve them with `docs/provenance/COMMIT_MAP_20261211.tsv`.
- The former nested checkout (`mynah-s2s/research/upb`, frozen at original commit `4a88d03`) is an archive: never
  edit or commit there; read historical `research/upb/...` paths from this repository's root.
- The lab machines still run from their own deployed trees (pinned by hash). No checkout of this repository exists
  there yet (`docs/coordinator.md`, migration stages).

## Running (as last verified 2026-12-11 10:33 UTC; re-verify before acting)
- Campaign R10 on both DGX machines, autonomous queues: replications of the held-out result (hybrid seeds 2 and 3;
  shuffled and flat controls), second held-out segment sˤ, cross-voice reuse panels, EOS at threshold −3, day tables.
- Budget: 33.8 of 60 GPU-hours consumed at 09:35 UTC; the day's queue was estimated at about 15.5 h more.

## Not yet done (in order)
1. Read the day's results — `reviews/20261211_afternoon/TONIGHT_PLAN.md` part 1 (what to read, with which caveats).
2. Validate the code of 2026-12-11 on a worker — `reviews/20261211_gap_cycle/VALIDATION_RUNBOOK.md`, then
   `experiments/r9/next/validation/run_prep_cpu.sh`. NOTHING under `experiments/r9/next/` has run on a worker; its
   torch tests and shell wrappers were never executed.
3. Release the prepared experiments (all generated HELD by `experiments/r9/next/make_tonight_entries.py`): necessity
   (minimal causal table), sufficiency, joint holdout, q holdout, EOS dumps. Core about 6.65 GPU-h.
4. Rebuild the 9-11 December report with the day's results (`reviews/20261211_morning/report`).
5. Workers hold the 260-finding ledger; this repository's has 346. Reinstall with test evidence before any gated stage.

## Blockers and owner decisions
- Budget beyond 60 GPU-hours: needed for the relational shuffled parent (3.5 h + 2.2 h per map).
- Abstention limit for readouts with unaligned files (ledger OWN-32); signed authorisation file (L3-18).
- Agent CLIs on the workers (ARM64, unattended authentication): NOT TESTED (`docs/coordinator.md`).

## Ledger
346 findings: see `reviews/20261210_neon_r3_audit/AUDIT_LEDGER.md`; where each open one can be resolved:
`reviews/20261211_afternoon/LEDGER_TRIAGE.md`.
