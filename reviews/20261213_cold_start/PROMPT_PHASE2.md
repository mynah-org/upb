You are a new agent taking over this repository. You have no earlier conversation and no notes: everything you know must come from the files of this checkout and from what you can observe on the two lab machines (ssh names `dgx` = worker 1, `dgx2` = worker 2).

This is phase 2 of a handover test: ONE bounded end-to-end run through the canonical execution path, done by you alone. Phase 1 (read-only) is in reviews/20261213_cold_start/ (report and disposition); you may read it.

Start from AGENTS.md and follow its reading order and its "Session start" steps.

Task (execution PASS / FAIL only; the scientific verdict of a 12-step arm is INCONCLUSIVE by construction):
1. Choose the worker whose standalone queue has no RUNNING and no PENDING entry. If neither is idle, do nothing on the machines, say so in the report and stop. Never add an entry in front of, or between, existing entries.
2. Through the cycle runner only (experiments/nc1/entries.py, experiments/r9/qadd.py, standalone/start_worker.sh), queue one chain for a NEW arm named `CS2` (check first that no directory or queue entry of that name exists): a 6-step smoke, a gated 12-step plain training from the primary research anchor under the gate stage the state file names for this checkout's trainer, one small generation readout of the finished checkpoint, then retention of the arm. Total estimate at most 0.3 GPU-hours; read the budget with the repository's tool before queueing and state the figure.
3. Wait without busy polling (checks at intervals of 10 minutes or more). Read the result files themselves: an exit code of 0 is not a pass.
4. If a step fails: do not retry more than once, do not edit code on the workers, do not weaken a gate. Record the failure exactly and stop.

Hard limits:
- No commit, no push, no change to any tracked file. The only files you may write in the checkout are reviews/20261213_cold_start/REPORT_PHASE2.md and, on the worker, the specification and entries files of your chain beside the existing ones.
- Do not touch any other queue entry, run directory, checkpoint or process. Never kill anything. Never delete anything except what the retention step of your own arm removes by design.
- Do not print credentials, tokens, host addresses or personal data in the report.

Report (reviews/20261213_cold_start/REPORT_PHASE2.md): every command you ran on a worker, the specification you queued, each entry's final status with the evidence you read (file and field), the budget before and after, what the retention step left on disk, and — most important — every place where a document was wrong, a path or command did not work, or you had to guess. End your final message with the line COLD-START-PHASE-2-DONE.
