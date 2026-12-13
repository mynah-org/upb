# Research without the development machine (plan and what is verified)

> **Operational facts in this file are historical where they differ from `STATE.md` (live state, keeper, budget, queues) and `docs/PINS.md` (installed revisions, ledger, pins) — both rewritten on 13 December 2026.**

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
One agent turn with a task file, a write lock per checkout and a record of task, answer, commit and failure class.
It schedules nothing. Verified: read-only with one provider on the development machine
(`../reviews/20261211_migration/`); on worker 2 (ARM64 Linux, 2026-12-11) the wrapper itself runs — `flock` and
`timeout` present, an unauthenticated provider is classified `AUTH_EXPIRED` (exit 5), a missing one is skipped, the
run record is written. NOT verified: an authenticated turn on a worker, write mode, the second provider.
Known limits (review `../reviews/20261211_migration/NEON_MIGRATION_REVIEW.md`):
- Provider fallback is partial: `codex` reads the repository and may write; `agy` headless has no tools, answers only
  from the task file and is skipped in write mode. There is no write-mode fallback today.
- A sandboxed write-mode agent can change the checkout but CANNOT reach the queue tools, the staging directory or the
  other machine; an unsandboxed one can reach everything, including what it must not. Neither is acceptable for an
  unattended loop: see the design below.

## Design for unattended work on two machines (NOT built; smallest version that is safe)
1. **One coordinator, on worker 1 only**, against one checkout. Worker 2 runs its queue worker and nothing else; its
   queue is read and fed from worker 1. Two writing agents on two checkouts would diverge state, race on the shared
   budget and queue duplicates. Moving the coordinator to worker 2 is a manual, owner-made switch.
2. **A broker command for everything outside the checkout** (add HELD entries, release, stage, CPU preparation): a
   small deterministic script, not an agent, that fetches the peer's live queue (refusing if it cannot), runs the
   budget guard and the ledger gate, and releases only entries of a plan file the owner approved. The agent calls the
   broker; it has no other write path to queues, runs or the budget file (enforced by file permissions, not by
   instruction).
3. **A tick wrapper** around `run_agent.sh`: skip the turn when queues, `STATE.md` and `HEAD` are unchanged; refuse on
   a dirty tree, low disk or a pause file; cap turns per day; after two failed turns or an authentication failure
   write the pause file and stop.

## Broker and tick wrapper (written and reviewed 2026-12-11; NOT deployed, autonomy NOT demonstrated)
`tools/coordinator/broker.py` (status / release of entries of an approved plan / hold; one call at a time; budget and
disk guards; a fresh peer snapshot; every call logged) and `tools/coordinator/tick.sh` (skip when nothing changed
since the end of the last turn; refuse on a pause file, a dirty tree, low disk, the daily cap; pause after two
failed turns or an authentication failure). Tests: `tests/test_broker.py` (the tick test runs on Linux only; it
passes on worker 2). Two reviews of the first version found blockers, all closed (ledger EV2-05).
Before it may be called unattended: (1) the owner's interactive logins below; (2) a configuration file and an
approvals file on worker 1; (3) the agent under its own Unix user, with the queues writable only through the broker
(until then the broker is a checked path, not an access control); (4) a run of several days in read-only mode.

**Interactive steps only the owner can do** (credentials are never copied between machines by an agent):
1. Codex on a worker: `ssh dgx2`, then `~/agent-cli/codex/codex login --device-auth`; open the address it prints in a
   browser on any machine, enter the code, then `~/agent-cli/codex/codex login status`. (Alternative without a
   browser: `printenv OPENAI_API_KEY | ~/agent-cli/codex/codex login --with-api-key`.) The same on worker 1 once
   the binary is copied there (`~/agent-cli/codex`, release `rust-v0.177.1`, sha256 of the archive `e62e2d16…8186`).
   **State 2026-12-11 22:00 UTC, worker 2**: logged in ("Logged in using ChatGPT"); the helper binary
   `codex-code-mode-host` of the same release had to be installed beside `codex`. A read-only turn through
   `run_agent.sh` then answered, but could not run any command: the sandbox fails with
   `bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted` (the system restricts unprivileged user
   namespaces: `kernel.apparmor_restrict_unprivileged_userns = 1`). So Codex CANNOT yet read the repository on a
   worker. Options, all the owner's: allow user namespaces for this binary with an AppArmor profile (system change,
   needs sudo); or run the agent without its sandbox under a separate, unprivileged Unix user that can read the
   checkout and call only the broker (the access control both reviews ask for anyway). Running it unsandboxed as the
   lab user is not acceptable. The wrapper recorded this turn as COMPLETE because an answer file was written: a
   known weakness (an agent that says it was blocked is not a failed run for the wrapper).
2. Antigravity: not installed on the workers. Its official installer puts an ARM64 Linux binary in `~/.local/bin`
   and its sign-in prints an address to open in a browser; neither was run here (read the installer first).
3. Approvals of plans: one line per plan in the approvals file, `<sha256>  approved by <who> on <YYYY-MM-DD>`.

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
| The Codex and Antigravity command-line tools run on the workers (ARM64 Linux) | **Codex: yes** — the release binary `codex-aarch64-unknown-linux-musl` 0.177.1 runs on worker 2 from `~/agent-cli/codex` (a user directory, nothing system-wide; no Node needed). **Antigravity: not tested** — an ARM64 Linux build exists (official installer); read the installer before running it, and note the reported start-up crash on kernels with a 39-bit address space |
| They can authenticate unattended and stay authenticated | Codex on worker 2 is NOT logged in: the owner logs in once on the worker (`~/agent-cli/codex/codex login`, device flow) — credentials are never copied from another machine by an agent; then rerun after a day and after a reboot |
| Quotas allow a standing loop | measure tokens per turn on the onboarding task; set the loop interval from it |
| A persistent session survives restarts | tmux + cron `@reboot`, as the queue workers do |
| Two agents cannot write the same checkout or start duplicate GPU jobs | one coordinator on one machine (design above); the write lock covers one checkout only |
| An agent cannot exceed the budget or release a gated stage | TRUE only for generated entries (guard and gate are in their commands); an agent with a shell on the worker can bypass them: needs the broker and file permissions |
| Secrets for the providers are not exposed | provider credentials stay in the worker's user configuration, outside the repository and outside task files |
Authorisation boundary for an unattended agent (proposal, owner to confirm): may read everything, run CPU checks,
add HELD entries, update `STATE.md` and dated notes; may release only entries of a plan the owner approved, within
the ceiling; may not push, change the ceiling, delete, or touch provenance.
