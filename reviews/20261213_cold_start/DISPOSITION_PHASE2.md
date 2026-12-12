# Cold-start handover, phase 2: one bounded end-to-end run by a fresh session (12 December 2026, 22:13-22:36 UTC)

A fresh Codex session, given `PROMPT_PHASE2.md` and the checkout only, chose the idle worker (worker 2), read the
budget (83.36 of 140 GPU-hours), wrote one specification, generated its entries with the cycle runner, queued the
arm `CS2` — a 6-step smoke, a 12-step plain training from the anchor under gate stage `R6P`, one zˤ-panel readout,
retention — and read each result file. All four entries ended PASS; retention left the snapshot with its equality
proof and FLAC audio. `REPORT_PHASE2.md` is its report, unedited; `codex_phase2_last_message.txt` its last message
(a local path removed). The queue shows the same four entries complete (checked from the coordinator at 22:34 UTC).
**Verdict: the handover is VERIFIED FOR EXECUTION of one bounded chain through the canonical path, by one provider,
on one worker.** Not verified: a second provider with write access; a session that has to RECOVER (a failed step,
an orphaned entry); deciding a conditional branch; the scientific side (a 12-step arm is INCONCLUSIVE by design).

| # | gap the session reported | disposition |
|---|---|---|
| 1 | the anchor's path on worker 2 differs from worker 1's (`runs/FROM-PEER/W2-HYBRID/…` and its `.json` companion); phase 1 had guessed worker 1's layout | FIXED: `docs/MODEL_REGISTRY.md` names both paths |
| 2 | no `rg` on the workers | noted in `docs/STANDALONE.md` ("grep and find only") |
| 3 | a quoting error of its own in a read-only check | none |
| 4 | no `apply_patch` on the workers: a specification is written locally and copied | noted in `docs/STANDALONE.md` |
| 5 | the runner generates PENDING entries while the general text speaks of HELD | `AGENTS.md` already states both lanes' behaviour; the sentence is moved next to the runner's usage in `docs/STANDALONE.md` |
| 6 | queue records keep `artifact_state: UNVERIFIED` although the result files are complete | TRUE and by design today: entries of the cycle runner carry no `expect` specification, so the worker cannot verify artifacts. OPEN (backlog item 3 of `PLAN.md`: readouts and expectations as queue entries) |
| 7 | the checkout changed under it (the coordinator was committing) and the ledger rebuild printed a count that did not match the committed ledger | TRUE: a cold-start session and a writing coordinator must not share one checkout. Rule added to `docs/agent-workflow.md`: a second agent works in its own clone |
Cost: about 0.1 GPU-hour (the budget reading before and after includes the other worker's work).
