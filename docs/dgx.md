# Lab machines: queues, budget, recovery, storage

> **Operational facts in this file are historical where they differ from `STATE.md` (live state, keeper, budget, queues) and `docs/PINS.md` (installed revisions, ledger, pins) — both rewritten on 13 December 2026.**

Two DGX machines of equal standing (ssh aliases `dgx` = worker 1, `dgx2` = worker 2; ARM64, unified memory, one GPU
each). Addresses and the home path are machine-local configuration, not repository content. Paths below are
relative to the worker's home.

The git repository is never executed in place by the workers: the live queues are the files in the table below (not
the repository's top-level `queues/`), the live code is the hash-pinned tree under `$R9` (never edited in place; the
repository's `scripts/eval_upb_native.py` is NOT the pinned evaluator), and unvalidated code is staged to its own
directory with `stage.sh`. Until the probe scorer and the STIT revision are shown identical on both machines
(ledger OWN-41), every panel readout runs on worker 1, with scorer and STIT hashes in the job's provenance.

| what | where |
|---|---|
| staging root (`$STAGE`) | `~/fable-upb-staging` |
| campaign tree (`$R9`), deployed and hash-pinned | `$STAGE/regression/upb_native_r9` (`v2/` evaluator, `v3/` gate tools, `acq/`, `runs/`, `panels/`, `audit/`) |
| queues | `~/upb-remote-evacuation-20261129/coordinator/upb_dual_dgx/queues/campaign_20261209_dgx1r9x.json` (worker 1), `…dgx2r9z.json` (worker 2) |
| CPU wrapper (memory guard, the right Python) | `$STAGE/cpu.sh SCRIPT ARGS` |
| staging of unvalidated code | `$STAGE/gap_cycle_20261211` (created by `experiments/r9/next/validation/stage.sh`) |

## Rules
- One GPU job per machine, only through the queue. An entry is `PENDING` or `HELD`; training stages are released by
  their gate entry, prepared entries by hand (`qrelease`). Tools (deployed copies under `$R9`): `qadd.py`,
  `qstat.py`, `qrelease.py`, `qhold.py`, `qretry.py`, `qrecover.py`, `qdryrun.py` (dry run before adding).
- **Budget**: `python3 $R9/v3/budget_guard.py OUT.json CEILING EST R10 QUEUE PEER_QUEUE_SNAPSHOT`. The ceiling
  (cumulative, everything consumed included; the current ceiling and the last reading are in `STATE.md`; for standalone work read it with `standalone/budget.py` after sourcing `standalone/env.sh`)
  is in `$R9/audit/budget_ceiling.json` and is changed
  only by the owner. Every GPU command of a generated entry starts with the guard. The peer snapshot is a copy of
  the OTHER worker's live queue (`$R9/peer/runs/QUEUE-SNAPSHOT/`, refreshed by `peer_sync.sh`): before releasing
  anything by hand, refresh it and treat an unreachable peer or an old snapshot as a refusal.
- **Ledger gate**: `python3 $R9/v3/audit_ledger.py gate $R9/audit/AUDIT_LEDGER.json STAGE OUT.json --evidence-root $R9`.
  The workers' ledger is installed from this repository TOGETHER with the matching test evidence under
  `$R9/runs/AUDIT-EVIDENCE/` (procedure used so far: `reviews/20261210_neon_r3_audit/validation_scripts/`); never
  edit the deployed JSON in place, and check that the gate passes before releasing a gated stage. Installed
  on both workers on 2026-12-12 (385 findings, sha256 `18b8ee8b…d387`).
- **Time and state**: read `date -u` on the worker; verify the queue before saying something runs.
- **Waiting**: no polling loops. One background waiter with checks at least 10 minutes apart; a waiter that exits
  when ssh fails must not report "finished".
- **Never**: kill by pattern, delete under `runs/` (move to `runs/_moved_aside/`), touch another arm's directory,
  edit a deployed pinned file, run a model outside the queue (CPU model runs go through `cpu.sh`).
- **Memory**: large loads can freeze a machine (unified memory): lean loaders and the page-cache guard on every large
  job. **Disk**: at least 100 GB free; an arm writes about 4-13 GB.
- **Recovery after a power cut or a dead lane**: `experiments/r9/power_recover.sh`, `start_worker.sh`,
  `night/night_keeper.sh` (cron). Known open points of these tools: ledger findings L3-*, L4-*, LO-* (triage:
  `../reviews/20261211_afternoon/LEDGER_TRIAGE.md`, group DEPLOY).
- Queues run without the development machine. What does NOT yet run without it: deciding, generating and releasing
  new entries (`coordinator.md`).
