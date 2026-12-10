# Queue safeguards v3 — deployment procedure (DRAFT, not reviewed, not authorised)

Status 2026-12-10: written after the second infrastructure review (`LUNA_INFRA_V3_REVIEW.md`, finding 2: a rolling,
lane-by-lane upgrade is unsafe). The ledger stage `W2_DEPLOY` stays blocked until this procedure has been reviewed
independently (L3-02) and the owner has decided on per-job supervision (L3-03). Nothing here is to be executed
tonight: both machines run validated campaign work on their current workers.

Applies to one machine at a time. "Old" = any worker below safeguards v3.

## Preconditions (all must hold; otherwise stop)

1. Ledger gate `W2_DEPLOY` passes on the machine (`audit_ledger.py gate ... W2_DEPLOY`).
2. No entry is RUNNING in any lane of the machine and the GPU is idle (`qstat.py` of every queue, `nvidia-smi`).
   A deployment never interrupts an experiment: wait for the running entry, or choose another window.
3. The owner has authorised the window (date, machine).
4a. Per-job supervision needs a systemd user manager that outlives logins and exists after a boot: lingering must be
    enabled for the campaign user (`loginctl enable-linger <user>`; check `loginctl show-user <user>` → `Linger=yes`,
    and `systemd-run --user --scope true` from a cron-like environment with only `XDG_RUNTIME_DIR=/run/user/<uid>`).
    This is a machine setting: it is changed in the authorised window, recorded, and never during a running job. A
    worker started with `--job-scope systemd` refuses to start when it cannot create a scope.

## Stop the world

4. Stop the keeper for the duration (comment its cron line; note the time).
5. For every lane: end the worker's tmux session by name (`tmux kill-session -t upb-<lane>`); never a pattern kill.
   Stop the serial gate and `auto_retry.sh` by their exact PIDs. Verify with the process list that no
   `queue_worker.py`, `serial_gate.py` or job process of the campaign remains (`qlive.py <runtime>` per lane: exit 0).
6. Copy every queue file beside itself (`<queue>.before_worker_v3_<stamp>`). Copy the deployed `queue_worker.py`
   and the queue tools beside themselves. Nothing is deleted.

## Bring the queues to a known state

7. `qdryrun.py <new worker source> <queue>` for every lane, read in full:
   - `malformed` must be empty or understood;
   - `running_now` must be empty (a stale RUNNING entry is resolved first: `qstale.py` for an obsolete one,
     `qrecover.py` otherwise, each with its reason);
   - `may_start` must contain ONLY entries of the current campaign that are meant to run. Every historical or
     obsolete entry in it is put on HOLD (`qhold.py`, reason "obsolete historical entry, archived <date>") and the
     dry run is repeated until `may_start` is clean;
   - `may_start_if_released` is read for every hold: releasing a hold must not launch obsolete work;
   - `declared_cpu_only` is checked entry by entry (a command that touches the GPU must not carry `"gpu": false`).
8. No entry may be held with the reason `SERIAL`: the serial gate is not part of a v3 deployment (the machine GPU
   lock gives the exclusion; order inside a lane is the list). A lane that needs an order across lanes is merged
   into one lane instead.

## Install and start

9. Install `scripts/queue_worker.py`, `qlive.py`, `qrecover.py`, `qstale.py`, `qretry.py`, `qrelease.py`,
   `qdryrun.py`, `start_worker.sh`, `power_recover.sh` from the reviewed commit (digests recorded in the ledger
   evidence). Verify the digests on the machine.
10. Start ONE lane with `start_worker.sh`; verify in its heartbeat: `safeguards` v3, `gpu_lock` = the machine's
    absolute lock path, `job_scope` = `systemd`, `waiting` empty or as expected, `malformed` 0; while its first entry
    runs, `systemctl --user list-units 'upb*-<lane>-*.scope'` shows exactly one scope holding the job's processes. Then the other lanes, each verified the same
    way: every lane must show the SAME `gpu_lock` path.
11. Watch the first entry of each lane start and finish; check that no two GPU entries of different lanes overlap
    (start / finish times in the queues).
12. Re-enable the keeper (its start command is `start_worker.sh`, which now recovers the lane before every worker
    start). Record the deployment in the ledger (evidence: dry runs, heartbeats, first entries).

## Roll back

13. If any check of steps 10-11 fails: end the worker sessions by name, restore the copied worker and tools, restore
    the queue copies ONLY if no entry changed status since the copy (otherwise keep the current queues and put the
    affected entries on HOLD), restart the previous setup, record what happened as a new finding.

## Known limits (stated, not solved by this procedure)

- Supervision is by control group (systemd user scope per command): a process that leaves its session, process
  group and descriptors stays in the scope, is killed with it on a timeout, is killed and reported when its command
  exits, and keeps the GPU busy for every lane while it lives (tested on the workers with such processes). Not
  covered: a process that moves itself to ANOTHER control group (needs `systemd-run` / D-Bus calls from inside the
  job: none of the campaign's launchers does that), and GPU users outside the campaign's workers.
- After a reboot, lanes are recovered and started by `power_recover.sh`; an entry is re-queued only with positive
  evidence that its job is dead (the reboot itself is such evidence).
- The power-cut validation executed four scenarios on the CPU (ledger LO-10); a cut during a checkpoint write or a
  queue write was not executed (LO-21, L3-19).
