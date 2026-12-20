# Incident receipt — D3b enqueue (2026-12-20T23:37–23:40Z)

Three defects, all in coordinator-built queue entries/tooling. All failed
closed; no training ran on a wrong configuration, no checkpoint was
overwritten, no gate was bypassed.

## D3B-01 — enqueue to the non-live queue file (dgx2)

The D3b entry set was first appended to
`~/upb-runtime/worker/standalone/queue.json`. The live dgx2 keeper reads
`~/upb-runtime/queues/standalone.json` (process 1669900,
`queue_worker.py --queue .../queues/standalone.json`); a sync copy
overwrote the append within seconds. Recovery: re-appended to the live
file (backup `standalone.json.bak-20261220T233750Z`). The wrong-file
append is gone (overwritten by sync); the backup
`worker/standalone/queue.json.bak-20261220T233726Z` records it.

Lesson: always confirm the keeper's `--queue` argument before enqueueing;
`worker/standalone/queue.json` is not the live queue on dgx2.

## D3B-02 — `mkdir -p` sabotages eos_dump entries

Dump commands built by `build_d3a.py` (and inherited by transforms) run
`mkdir -p <outdir> && python .../eos_dump.py --out <outdir>`. eos_dump
refuses a pre-existing out dir (`<dir> exists`, rc 6, fail-closed).
Affected and failed fast:
- dgx: `EOSDUMP-S60-R1-pv11/pt11` (rc 6). Fixed retries enqueued as
  `EOSDUMP-S60-R1B-pv11/pt11` with fresh out dirs `EOSDUMP-S60-R1B/...`
  and no mkdir (2026-12-20T23:39Z).
- dgx2: accidental duplicate R1 dumps (from the D3a transform; they never
  belonged on dgx2) failed rc 6 — terminal, recorded, harmless. Their
  empty out dirs `exp/nc1/EOSDUMP-S60-R1/{pv11,pt11}` on dgx2 are left
  in place.
- Still pending with the same bug: dgx `EOSDUMP-S61-D3A-C1000/C2000/C3000`
  dumps (will fail fast after D3a train; fixed retries to be enqueued at
  harvest with `EOSDUMP-S61-D3AR1-...` out dirs). The D3b retry set ships
  dumps without mkdir (`EOSDUMP-S61-D3BR1-C3000-*`).

Empty failed-attempt dirs on dgx (`exp/nc1/EOSDUMP-S60-R1/{pv11,pt11}`)
are left in place (nothing removed).

## D3B-03 — ledger gate refusal: grad_probe3.py in the dgx2 checkout

First D3b train attempt (`...D3BAR-23-TRAIN`, 23:38:05Z) refused in 4 s:
`gate result refused: the checkout's trainer is not revision r8 of stage
VELDIST8: ['upbn/grad_probe3.py']`. The Q5 grad-probe module, deployed to
dgx2's `~/upb/upbn/` earlier, changes the hashed trainer set. The gate
correctly failed closed; the diagnostic module is not part of the trainer
import path, but the gate hashes the tree — deployment location matters.

Recovery (no gate edit): `grad_probe3.py` preserved byte-identical
(sha256 `c0be1a52bc8cc73e43bc0b031e13f1d86c2ecf477c45973b5a5c1363afea43c7`)
at `~/upb-runtime/staging-step4/held-from-checkout/grad_probe3.py` on dgx2
and removed from `~/upb/upbn/`. dgx never had the file; both checkouts are
now symmetric w.r.t. trainer trees. Retry train `...D3BAR-23R1-TRAINR1`
started 23:39:21Z and passed the gate.

Forward rule: diagnostic modules must not be deployed into `upbn/` of a
worker checkout unless a gate revision bump (reviewed) covers them.
Deploy under the staging tree and import by path, as other diagnostics do.

Note: `git status` on dgx2 shows `M upbn/acquire3.py`, `M upbn/objective3.py`
vs commit ef1cb71 — the deployed r8 trainer content is uncommitted on the
worker (pre-existing state, untouched here; the gate passes on it).

## Current state after recovery

- dgx: D3a train RUNNING (started ~23:34Z); EOS R1B retries PENDING after it.
- dgx2: D3b TRAINR1 RUNNING (23:39:21Z); 22 dependent entries PENDING.
- Budget impact of failures: ~0 GPU-h (all refused/failed in seconds).

Status: D3B-01/02/03 recorded; ledger findings to be added in the next
ledger rebuild (ids S62-01..03 proposed).
