# Independent review — queue worker dependency propagation, its deployment plan, and the audit release gate

You are a senior engineer reviewing recovery / scheduling infrastructure of a two-machine research queue. READ-ONLY:
modify nothing, run no network or GPU work. You may run read-only shell commands and pure Python (the code here has
no third-party dependencies; you MAY import `code/queue_worker.py` and `code/qdryrun.py` and run simulations on the
JSON files in `live/`, writing nothing to disk; do not run the tests that start a real worker for more than a few
seconds). Paths and names are scrubbed. Be adversarial; no praise.

## Context
- `code/queue_worker.py` "safeguards v2" (diff in `diffs/queue_worker_v1_to_v2.diff`): before each admission the
  worker blocks PENDING entries behind a dependency in a final non-accepted status (transitively, with a kind:
  retryable / definitive / transitive) and re-opens only entries it blocked itself when the dependency recovers.
- It was deployed on worker 1 today. A dry run had listed only the entries to be blocked; an entry that ACCEPTS
  blocked dependencies became admissible and ran (harmless by luck). `code/qdryrun.py` was written afterwards.
  `live/worker1_lane_t_before_deploy.json` / `..._after_deploy.json` are the real before / after of that lane.
- Next: deployment on worker 2, whose historical lane is `live/worker2_lane_t.json` (lane y:
  `live/worker2_lane_y.json`, which shows an entry RUNNING since the morning that is probably stale). Worker 2 runs
  several lanes with one GPU; a `serial_gate.py` process releases HELD entries tagged SERIAL one at a time.
  Plan: (1) run qdryrun on every lane; (2) put on HOLD (qhold.py, reason "SUPERSEDED ...") every entry it lists
  under would_start, and any entry behind them; (3) re-run qdryrun until would_start is empty; (4) back up queue
  files and the old worker; (5) install the new file; stop each lane's worker by exact PID while nothing is RUNNING
  (their shell loops restart them); (6) check heartbeats report safeguards/2 and that no entry started.
- `code/audit_ledger.py` is the release gate of the research stages (ledger `records/AUDIT_LEDGER.json`, rules in
  `records/AGENTS_ledger_section.md`); `code/qrelease.py` releases HELD entries against a passing gate file;
  entries carry the gate in their preflight. `code/readout_check.py` validates evaluation directories.
- The trainer launcher `code/run_acq3_train.sh` recovers interrupted runs; `code/run_acq3_cpu_powercut*.sh`
  validated that with real kills.

## Questions (answer each; give file:line and a concrete failing scenario for every defect)
A. `reconcile_dependencies` / `apply_reconciliation` / `admission` / main loop: correctness and termination; can an
   entry be blocked or re-opened wrongly; HELD / RUNNING / final entries ever changed; interaction with `requires`
   blocks, with `allow_dependency_status` lists that contain BLOCKED / FAILED, with the legacy default allow-list,
   with entries lacking fields; is the retryable / definitive classification right for (rc != 0 with a result
   file reporting a fail status), (rc != 0 no result), (timeout), (preflight failure), (INCONCLUSIVE with taxonomy
   TECHNICAL_FAILURE); what happens to `gate` markers of the serial gate when an entry is blocked and re-opened; can
   re-opening start a job next to a serial job; ledger / registry lines written once or repeatedly; crash safety
   between the queue save and the registry append.
B. `qdryrun.py`: does `simulate` really list every entry that could start after deployment (both outcome branches,
   `requires`, entries accepting FAILED / BLOCKED, cascades through several levels)? Run it on the two worker-2 lanes
   and report would_block / would_reopen / would_start. Reproduce the worker-1 side effect from the before file.
   Anything it misses? Is the plan above sufficient to guarantee that NO obsolete training or evaluation starts on
   worker 2? What exactly should be put on HOLD? What about the stale RUNNING entry in lane y (what will the new
   worker, `qrecover.py`, `power_recover.sh` do with it)?
C. `qretry.py`, `qrelease.py`, `qhold.py`, `serial_gate.py` with the v2 worker: any path that releases a HELD entry
   without the gate, starts two GPU jobs at once, or loses history.
D. `audit_ledger.py` gate: can it report COMPLETE while a blocking finding is unresolved, evidence is stale /
   from another revision / missing, or the ledger is inconsistent? Weak points of the evidence model (kinds tests /
   run / record; `record` evidence has no source check; repository evidence tied to a commit by declaration;
   parametrised test matching by prefix). Check `records/AUDIT_LEDGER.json` itself: findings marked VERIFIED whose
   named evidence does not actually exercise what the description says; blocking classification errors (a finding
   that should block R10_RELEASE / R10_READOUT but does not); DEFERRED items whose mitigation is not real.
E. `run_acq3_train.sh` recovery + `payload_compare.py` + the two power-cut scripts: does the validation prove what
   is claimed (bit-identical recovery)? Scenarios not covered (kill during checkpoint write, during the atomic
   rename, two recoveries in a row, recovery under the queue's own `qrecover.py` which may move the partial
   directory aside).
F. `readout_check.py`: holes (what invalid evaluation still passes).

## Output (Markdown)
1. Verdict: is the worker-2 deployment plan safe as written? If not, the exact additional steps.
2. Defects by severity (BLOCKER / HIGH / MEDIUM / LOW) with file:line, scenario, minimal fix, CONFIRMED / PLAUSIBLE.
3. Results of your simulations on `live/` (lists of ids).
4. Ledger review (question D): specific finding ids to downgrade, re-classify or re-open, with reasons.
