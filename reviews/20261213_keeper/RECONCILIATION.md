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
