# Research without the development machine (plan and what is verified)

## What already runs without it
The two queues, their workers, the budget guard, the ledger gate, recovery after a power cut (`dgx.md`). Entries
that exist keep running; nothing new is decided.

## What still depends on a person or an agent session
Reading results, deciding the next experiment, generating entries, releasing HELD entries, reviewing code,
updating the ledger and the state. Until 2026-12-11 this was done from one vendor's agent on the development machine.

## Separation (keep it)
- **Deterministic layer** (no LLM): training, evaluation, checkpoints, recovery, budget, gates. Lives in
  `experiments/r9` and on the workers. It must refuse by itself what is not allowed.
- **Agent layer** (replaceable): decisions, implementation, interpretation, review. It acts on the deterministic
  layer only through its tools (`qadd`, `qrelease`, generators), never around them.

## Minimal coordinator: `tools/coordinator/run_agent.sh`
One agent turn with a task file, a write lock per checkout (one writing agent at a time; a lock whose process is
gone is taken over) and a record of task, answer and commit. Provider fallback is PARTIAL: `codex` reads the
repository and may write; `agy` headless cannot use tools, so it only answers from what the task file itself
contains and is skipped in write mode. It schedules nothing. A persistent loop is a cron line
or a tmux session that calls it with a standing task ("read STATE.md, read the queues, act within the plan and the
budget, update STATE.md"); that loop is NOT set up.
Verified on the development machine only: one read-only turn with a fresh agent that had no earlier context
(`../reviews/20261211_migration/onboarding_run1/`: task, answer, log, run record). The write mode, the fallback to
the second provider and any run on a worker are NOT verified.

## Migration stages
1. Inventory and preservation — done (this repository; `reproducibility.md`).
2. Standalone repository validated locally — pure tests and ledger pass here.
3. Path dependencies — worker scripts hard-code `$STAGE` and the campaign tree; they are deployed copies and are not
   changed. `experiments/r9/next/validation/stage.sh` copies from the repository root and works from this one.
4. Isolated checkout on each worker (`~/upb`, read-only use at first) — NOT DONE (network unreachable when written).
5. Compatibility with checkpoints and data from that checkout — NOT DONE (the validation runbook is the test).
6. Switch at a safe boundary: after the current campaign's entries end, new entries are generated from the worker's
   checkout — NOT DONE.
7. Retire the nested checkout (`mynah-s2s/research/upb`) — only after 4-6 and the owner's confirmation. Until then
   it is frozen at commit `4a88d03`: do not commit there.

## Unverified assumptions (test each before relying on it)
| assumption | how to test |
|---|---|
| The Codex and Antigravity command-line tools run on the workers (ARM64 Linux) | install in a user directory, `--version`, one read-only turn through `run_agent.sh` |
| They can authenticate unattended and stay authenticated | log in once on the worker; rerun after a day and after a reboot |
| Quotas allow a standing loop | measure tokens per turn on the onboarding task; set the loop interval from it |
| A persistent session survives restarts | tmux + cron `@reboot`, as the queue workers do |
| Two agents cannot write the same checkout or start duplicate GPU jobs | the write lock (per checkout) and the queue's one-job rule; a second worker's agent uses its own checkout and its own lane |
| An agent cannot exceed the budget or release a gated stage | budget guard and ledger gate are in every generated entry; an agent has no other path to the GPU |
| Secrets for the providers are not exposed | provider credentials stay in the worker's user configuration, outside the repository and outside task files |
Authorisation boundary for an unattended agent (proposal, owner to confirm): may read everything, run CPU checks,
add HELD entries, update `STATE.md` and dated notes; may release only entries of a plan the owner approved, within
the ceiling; may not push, change the ceiling, delete, or touch provenance.
