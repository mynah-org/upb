# Keeper of the standalone queue worker: three independent reviews and their dispositions

| round | files | verdict | what was done |
|---|---|---|---|
| 1 (`PROMPT.md`, `NEON.md`) | first version | NO-GO: one critical (a living orphan is not seen when the queue shows no RUNNING entry), six high (the lock probe took the lock and could make a starting worker refuse itself; a failed start cleared the attention flag; the start budget could be defeated; an unbounded wait on the queue lock; a stuck tmux session waited for ever; uncaught errors), fourteen surviving mutations | rewritten: kernel lock table read (never taken), the lane's liveness check, completed runs as progress, bounded queue lock, wait escalation, every error a recorded attention; tests with the real worker on Linux |
| 2 (`PROMPT_SECOND.md`, `NEON_SECOND.md`) | rewrite | dry-run GO WITH CHANGES, live NO-GO: eight changes (paths made absolute before the change of directory; the budget reset on removal or retry of a completed entry; a start slot burnt by a late stop; the heartbeat message; non-finite state values; the lock-table match by field; `remain-on-exit`; five missing tests and four that could not fail; the cron line) | all eight applied; 30 tests on both workers |
| 3 (`PROMPT_THIRD.md`, `NEON_THIRD.md`) | corrections | `keeper.py`: every item CLOSED. Dry-run: GO. Live after one clean dry-run night: GO WITH CHANGES — four defects of the cron wrapper (a `--dry-run` after the name was silently dropped; the fallback log was created inside the checkout at every round; `cd` errors not captured; unsafe under `set -u`), no tests of the wrapper, seven surviving mutations, documentation gaps; `tmux set-option -w` | all applied: wrapper rewritten with three tests, the named assertions added, documentation completed; 34 tests on both workers; one tick of the corrected wrapper under `env -i` on each worker wrote a dated `healthy` line and nothing in the checkout |

Waived by the reviewer in round 3 (its own round-2 request): a stop-file check inside `start_worker.sh` — a person
starting a worker by hand while the keeper is paused must be able to.

**Status: PATCHED, not VERIFIED for live use.** Installed in cron on both workers with `--dry-run` only, from an
isolated copy of this checkout (`~/upb-keeper-validation/upb`), since 2026-12-12 21:50 UTC. Conditions written by
the reviewer for the switch to live, to be checked on the night's `keeper_cron.log` and `keeper_decisions.jsonl`:
no gap between rounds, no undated line or traceback, no fallback log, no `attention`, no `start(dry-run)` while a
worker ran and no `healthy` while none ran, no two consecutive `wait`, no `idle` with an admissible entry pending,
no `keeper_state.json` or `KEEPER_ATTENTION` written during the dry run. The round-3 corrections of the wrapper
have NOT been reviewed in turn: a focused look at `keeper_cron.sh` and its three tests is owed before the switch.

## Round 4 (13 December, morning): the corrected cron wrapper and the dry-run night, before live use
`PROMPT_FOURTH.md`, `NEON_FOURTH.md` (Neon, effort high). Dry-run night on both workers: 57 rounds each without a
gap, `healthy` while the worker ran, `idle` after its 8-hour limit with an empty queue; no undated line, no
traceback, no fallback log, no `attention`, no state file. Verdict: **GO LIVE WITH CONDITIONS**.
| finding | class | what was done |
|---|---|---|
| the wrapper ignored the keeper's exit status: a keeper that could not run (no python, import error after a pull, no queue file, unwritable log) was silent | CONFIRMED NEW | any non-zero exit writes the fallback log and exits 1; test with exits 1, 2, 127 (fails on the old wrapper, 3 of 3) |
| the worker's pane did not load `env.sh`: under an existing tmux server, or one started by cron, it would not have the launcher's exports and might not run bash | CONFIRMED NEW (not exercised by any run so far: every worker was started by hand from a login shell) | the pane command loads `env.sh` itself under `/bin/bash` |
| a dot in the queue name (tmux reads `window.pane`) | CONFIRMED NEW (no such queue exists) | refused; tests |
| wrapper tests never asserted the working directory, had an unused parameter | CONFIRMED NEW | asserted; removed |
| `env.sh` does not check the status of sourcing `local.env` | ALREADY KNOWN, low | unchanged |
| the dry run did not exercise the START path (the queue was empty when the workers expired) | CONFIRMED | closed only by the supervised handoff below |
| live must run from the live checkout, not from the validation copy (it would restart the worker on frozen code) | CONFIRMED NEW | the crontab line moves to the live checkout |
**Conditions for dropping `--dry-run`, in order:** (1) this commit on both workers, `tests/test_keeper.py` there
(the three Linux tests not skipped); (2) the crontab line points at the live checkout, still `--dry-run`, one clean
round; lingering / `KillUserProcesses` checked; (3) `--dry-run` dropped before the natural expiry of the workers
started by hand at 06:53 UTC (about 14:53 UTC), with entries pending past it; (4) watched: the round after expiry
logs `start`, the state files are written, the session and the GPU job are alive two minutes after cron exits, the
next round logs `healthy`, no `KEEPER_ATTENTION`, no fallback log, checkout unchanged. Until (4) has passed on a
worker the keeper is not left unattended there. Stop at any time: `touch <runtime>/KEEPER_STOP`.

## Round 5 — review of the INSTALLED revision before the live switch (13 December, 13:35 UTC; `PROMPT_ROUND5.md`, `ROUND5_LIVE_SWITCH.md`; read-only enforced, nothing run by the reviewer)
Verdict: GO WITH CONDITIONS, for a supervised handoff only. Conditions checked on both workers at 13:36 UTC:
| condition | state |
|---|---|
| F1: a tmux server created by cron may not survive the cron session (linger, `KillUserProcesses`) | `Linger=no` on both; `KillUserProcesses` is not set in the logind configuration (the system default: user processes are not killed at logout); a tmux server on the default socket already runs on both, started from a login weeks ago, with sessions that outlived their logins — the session the keeper creates joins that server. Residual risk: a restart of the tmux server itself. The post-restart check includes "still alive two minutes after the cron round" |
| F2: the cron line must point at the live checkout | yes on both (`~/upb/standalone/keeper_cron.sh`), one line each, dry rounds log `healthy`, checkouts clean. **Worker 1's checkout is `3068d54`; worker 2's is `ef1cb71`** (six commits later, fast-forwarded at 08:42 UTC to bring specification files; no difference under `standalone/`, `experiments/r9`, the cycle runner, the trainer or the probe — checked with `git diff --stat`; trainings and gates have passed on it since) |
| pre-switch checks | no stop file, no attention file, no keeper state on either; free disk 833 / 968 GB; the python of `env.sh` is the running worker's |
| F3: a job leaving a detached descendant is invisible after a clean exit | ACCEPTED as a limit: the cycle runner's steps run in the foreground and wait for their children; not tested for every step |
| F4-F6: latches that need a person (stale RUNNING heartbeat, a session without the lock, three starts) | by design; `docs/STANDALONE.md` says how to clear each; the post-restart checklist of the review (its section 3) is the procedure |
| freeze manual queue edits and pulls during the window; one worker first | ADOPTED: worker 1 goes live first and is observed through the review's success sequence; worker 2 follows after it |

## Live switch — what was observed (13 December)
- Worker 1: live at 13:52 UTC; rounds `healthy` until an unexplained reboot of the machine at 14:34 UTC; round 14:40
  `attention` (a heartbeat said RUNNING, the worker was gone): nothing started, as designed. After the recovery by
  hand (`qrecover.py`, heartbeat moved aside, a pause while a legacy job held the GPU, the pause lifted), round
  15:00:01 `start`, new worker pid in `keeper.log`, the next entry RUNNING, session alive more than two minutes
  after the cron round, round 15:10 `healthy`, attention file removed, training progressing (step 750 at 15:11).
- Worker 2: live at 14:38 UTC; the old worker left at its time limit after its running entry; round 15:10:01
  `start`, new pid, next entry RUNNING, heartbeat live.
- Not covered by this observation: a restart of the tmux server itself; a job leaving a detached child (finding F3).
- A reboot also restarts the OLD campaign's lanes through that campaign's own `@reboot` script: on worker 1 its
  retry daemon released an old evaluation onto the GPU. The standalone keeper cannot know about it; it was paused
  by hand until the owner authorised stopping that job.
