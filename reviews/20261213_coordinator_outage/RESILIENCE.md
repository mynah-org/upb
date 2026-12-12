# Coordinator outage of 12 December 2026: what happened, what survived, what to remove

The development machine (the coordinator: agent session, SSH connections, reviewer calls, notification waiters)
rebooted without warning at about 18:39 UTC. Recovery started at 21:06 UTC from the repository alone
(`AGENTS.md` → `STATE.md` → `PLAN.md`), then the two workers were inspected directly. No command of the lost
session was replayed.

## Timeline (UTC; from the workers' queue files and logs)
| time | event |
|---|---|
| 18:11 | last commit before the outage, pushed (its `STATE.md` says 18:15) |
| 18:33 | third independent review started locally (prompt stored, answer empty) |
| ~18:39 | coordinator reboot |
| 18:40 | worker 2 finishes its whole queue (`K0L` with panels): idle from here |
| 18:45-18:47 | collection `c5` finishes on worker 1 (tmux on the worker), verdict file written |
| 19:15 | worker 1's queue worker ends at its 8-hour runtime limit after `FR1b-GEN-FR1000`; 6 entries stay PENDING |
| 21:07 | recovery: worker 1's queue worker restarted on the same queue (nothing re-run) |
| 21:10 | worker 2: revision-6 stage 2 queued (14 entries) after the stage-1 readout was written and committed |

## What survived without any help
- **Every GPU job and both queues.** No entry was lost, duplicated or left RUNNING-stale; 6 entries completed on
  the two workers after the reboot. Queue state, run directories, gates, budget records are on the workers.
- **Worker-side CPU chains in tmux** (`collect.sh` for `c5`): finished and wrote their tables.
- **The budget guard**: read on a worker at 21:06, 81.1 of 140 GPU-hours used; no orphan start records.
- **Everything committed and pushed**: plan of the night and of Sunday, review policy, handover reading order,
  cold-start report and disposition. The repository was sufficient to resume: no fact had to be asked.
- **Files on disk but not committed**: the third review's prompt, a release pre-publication check with its tests.
- Pins at 21:06 UTC: ledger hash identical on both workers and in the checkout (the checkout's ledger gained ten
  entries later that evening; the installed one is unchanged); trainer revision and evaluator bundles in place.
  The two workers do NOT hold the same STIT trees (ledger D13-10; shown not to affect any score or selection).

## What needed manual recovery
| item | cause | cost |
|---|---|---|
| worker 1 idle from 19:15 to 21:07 with 6 PENDING entries | the standalone queue worker has an 8-hour runtime limit and NO keeper (the old campaign lane has one, as a cron job on the worker); independent of the outage, but nobody was there to restart it | 1.9 GPU-hours of idle time |
| worker 2 idle from 18:40 to 21:10 | its next chain is conditional on a readout that only the coordinator session performs (read tables → apply the written rule → write the section → queue) | 2.5 GPU-hours of idle time |
| readouts of `K0s`, `K0L`, the French arms not started | each collection was launched by hand from the coordinator after its GPU chain | delay only |
| third independent review | a local process of the coordinator; died with it | re-run from the stored prompt |
| decision context of the last 25 minutes | lived in the conversation only (what was about to be done with the uncommitted files) | reconstructed from the files; anything said only in conversation after 18:15 is NOT recoverable |

## Remaining dependencies on the development machine, in order of what they cost
1. **Conditional continuation is a human-in-the-loop step.** A pre-registered rule ("stage 2 only if rules 1 and 3
   are met in one arm") is evaluated by the coordinator. Proposal: a worker-side decision step — a small script
   that reads the collection's tables, applies the rule as written in the plan file (machine-readable thresholds
   beside the prose), writes the verdict and releases the HELD chain or leaves it held. High-risk component: it
   needs tests and an independent review before it may release anything (`docs/REVIEW_POLICY.md`).
2. **No keeper for the standalone queue worker.** Proposal: a keeper on each worker (cron, every 10 minutes,
   `standalone/start_worker.sh` is already idempotent), after checking how a restarted worker treats an entry left
   RUNNING by a dead one.
3. **Collections and scoring are started by hand.** Done tonight as a worker-side chain
   (`$UPB_RUNTIME/exp/nc1/logs/wait_c7.sh`: waits on the queues, scores, writes DONE files). Proposal: make the
   readout a queue entry of the chain itself (CPU step with dependencies) instead of a side script.
4. **Independent reviews run only locally** (the reviewer's client is on the development machine). Acceptable:
   reviews are not time-critical; the stored-prompt convention made the re-run a single command. Keep writing the
   prompt to disk BEFORE the call.
5. **Notifications to the owner** originate from the coordinator session. With it down nothing reports. Proposal:
   a worker-side heartbeat that says "queue idle with PENDING entries" or "worker not running" through a channel
   that does not pass through the development machine.
6. **Result tables reach the repository through the coordinator** (copied and committed there). Until then they
   exist on one worker only. Proposal: collections also write to the peer.
7. **`STATE.md` is updated by the coordinator session at milestones**, so it was 25 minutes stale; the workers'
   queues were the truth, as the file itself says ("verify before acting"). No change proposed.

## What worked as designed and should stay
The repository as the only memory (`STATE.md` "START HERE"); rules written before runs, so a new session could
judge a finished arm without the session that launched it; queue entries with dependencies; fail-closed gates;
tmux on the workers for anything long; prompts and answers of reviews stored as files.
