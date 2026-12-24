# Keeper flake root-cause — `test_linux_a_killed_worker_with_a_living_job_is_never_restarted_beside_it`

CI run 51501816979, pure Python 3.11 job: `AssertionError` at
`tests/test_keeper.py:495`, expected output starting `attention:`, got
`healthy: a queue worker holds the worker lock`. Same code passed in a later
run. This report is read-only analysis; no code was changed.

## Verdict up front

**TEST-RACE.** The test synchronizes on only one of the two locks the keeper
consults before it is allowed to say `attention:`; when the killed worker's
two flock releases are not observed atomically, the keeper (correctly, in its
fail-safe direction) still sees a held lock and prints `healthy:`.

## What the test does

`tests/test_keeper.py:486-504`: queue `e1 = sleep 40`, `e2` pending (:487);
keeper started via `worker_cmd` (:488, defined :436-438 — real
`standalone/queue_worker.py` under `nohup … &`); wait until `e1` is `RUNNING`
and `heartbeat.json` carries a `child_pid` (:489); snapshot the heartbeat
(:490); `os.kill(worker_pid, 9)` (:491); wait until the **queue** worker lock
reads free (:493); keeper round must print `attention:` (:494-495). The
remainder (:496-499) edits the queue back to `PENDING` and requires the same
refusal — that part never executed in the failing run.

The wait helper polls every 0.3 s (`tests/test_keeper.py:450-456`, sleep at
:455) with a 20 s budget at :493. The keeper is a fresh subprocess each round
(`real()`, `tests/test_keeper.py:441-443`), reading the real `/proc/locks`
(no `--proc-locks` override; default at `standalone/keeper.py:264`).

## What the keeper does with the locks

`standalone/keeper.py:160-167` (`decide`):

- :160 reads **two** singleton locks: `<queue>.worker.lock` **and**
  `<runtime>/worker.lock`.
- :161-162: either unreadable (`None`) → `attention:` ("locks could not be
  read") — a different string from the failure.
- :164-167: **either held → `healthy: a queue worker holds the worker lock`**,
  returned immediately. This exact detail string exists only here
  (verified by grep over `standalone/`, `tests/`, `experiments/r9/`), so the
  failing run provably took this branch: at keeper-read time, at least one of
  the two locks still showed a holder in `/proc/locks`.

Everything the test actually wants to exercise — living-job detection via
`qlive.alive_reasons` (`standalone/keeper.py:182-187`), stale `RUNNING`
heartbeat (:196-198), orphan `RUNNING` entries (:202-204) — sits **after**
the lock short-circuit. The `healthy:` flip therefore never reached the
code under test; it is a precondition failure, not a disagreement about the
living job.

The worker holds both locks from `acquire_singleton([runtime/worker.lock,
queue.worker.lock])` (`standalone/queue_worker.py:519`; flock at :128-144),
and the job child runs in its own session (`:254`,
`start_new_session=True`), beating `RUNNING` heartbeat at :270-271, written
atomically via temp+`os.replace` (:90-96, used :526). `qlive` would in any
case have caught the job two more ways (`experiments/r9/qlive.py:45-66`:
job-lock flock probe, process-group membership :60-65).

## The race, precisely

Test precondition (:493): *queue lock observed free once.*
Keeper precondition for `attention::` (:160-167): *both locks free at read
time,* inside a subprocess spawned after that observation.

Two gaps between them, both timing:

1. **Two-lock release is not atomic (structural, certain).** SIGKILL teardown
   closes the worker's fds one by one; the kernel releases each flock at its
   own close. Observing the queue lock free does not logically imply the
   runtime lock is free at that instant, and the test never waits on the
   runtime lock. Under CI scheduler load the exiting thread can be delayed
   between releases longer than the keeper spawn latency, so the keeper's
   `any(locks)` (:164) still sees the second lock held → `healthy:`.
   (Which fd closes first is kernel teardown order; not measured here —
   either order leaves a window for the lock the test does not watch, and
   the observed output requires only that the unwatched/other lock was the
   late one in that run.)
2. **`/proc/locks` read during teardown can miss an entry (plausible,
   unverified).** `lock_held` (`standalone/keeper.py:58-76`) parses a
   seq_file snapshot; entries being removed during iteration can be skipped,
   yielding a premature `False` at :493 while the dying worker still holds
   the lock, with the keeper's later read seeing it correctly. This needs no
   inter-release window, only a teardown straddling the poll.

Either way the keeper's answer was the conservative one available to it: a
lock it could see held. The poll granularity (0.3 s, `tests/test_keeper.py:455`)
sets the observation grid, but the decisive interval is
poll-observation → keeper-read, which includes a full Python interpreter
startup (`tests/test_keeper.py:442`) — normally protective, overcome when
teardown itself is stretched by runner load.

Ruled out by the code as sole causes:

- **Heartbeat staleness**: there is none. A `RUNNING` heartbeat refuses at
  any age (`standalone/keeper.py:196-198`), and that branch is after the
  lock branch anyway.
- **Process-group liveness (`qlive`)**: also after the lock branch
  (`standalone/keeper.py:182-187`); it cannot produce `healthy:`.
- **Lock unreadable → `attention:`** (:161-162) is a different string.
- **Fd inheritance by the job child** keeping a flock alive after worker
  death would make :493 time out after 20 s, not pass-then-flip; and the
  child is spawned without `pass_fds` (`standalone/queue_worker.py:254`),
  i.e. CPython `close_fds=True` default, with singleton fds non-inheritable
  — inferred, not observed on the CI run (see NOT verified).
- **Wrong pid killed**: `os.kill` at `tests/test_keeper.py:491` would raise
  on a dead/wrong pid rather than pass :493; heartbeat is
  atomically replaced (`standalone/queue_worker.py:90-96`).

## Test race, real bug, or environment?

- **Real keeper bug — no evidence, and the flip direction argues against
  it.** The dangerous error would be `start:` beside a living job. The
  observed error is refusal (`healthy:` = do nothing, and note `healthy`
  also clears `KEEPER_ATTENTION` at `standalone/keeper.py:293-294` — mildly
  wrong bookkeeping for a just-killed worker, but no start, no duplication).
  For a real "restart beside living job" bug, both locks would have to read
  free while `qlive` (:182-187), heartbeat (:196-198) and orphan (:202-204)
  checks all also missed a 40 s `sleep` — three redundant signs, none
  implicated by this output. A real "never restarts the dead" bug would
  need a lock latched held after process death; flock release at fd close
  has no latch, and green runs of this same test show recovery works.
- **Environment-dependent proper (pid namespaces / `/proc` visibility) —
  no.** The test only runs where `/proc/locks` exists
  (`tests/test_keeper.py:21`, `@linux` at :485); it ran, in-segment with the
  keeper subprocess on the same runner VM (`.github/workflows/ci.yml:17,30-67`:
  single serial `pytest` invocation, no xdist, only `pytest`+`numpy`
  installed :29). Runner CPU noise amplifies the timing window; it does not
  create a distinct mechanism. The same race is available on a loaded DGX.
- **Test race — yes**, per §"The race" above: precondition (:493) is
  strictly weaker than the keeper's (:160), differing in scope (one lock of
  two) and in time (a past poll vs a later subprocess read).

**Same-pattern exposure:** the sibling linux test waits on the queue lock
alone before expecting `start:` (`tests/test_keeper.py:475-477`) — the
mirror-image flip (`healthy:` instead of `start:`) is available there too.

## Git history

`git log --oneline -- tests/test_keeper.py standalone/keeper.py` shows five
commits: `9aec7563` (keeper + tests introduced), `94699130` (rewrite after
independent review; introduces this test — `git log -S killed_worker`),
`634d92fa`, `ad6e4905` (review rounds 2–3), `ce5144a5` (fourth review; cron
wrapper tests). No commit references a flake (`git log --grep=flake` empty, and
no later commit touches the wait at `tests/test_keeper.py:493`). This is the
first recorded occurrence; nothing was previously hardened here.

## Minimal fix direction (proposed, NOT implemented)

Test-side synchronization only; the keeper's lock-first ordering is
deliberate fail-closed design (`standalone/keeper.py:4-16`) and should not
move:

1. At `tests/test_keeper.py:493`, wait for **both** locks free (queue and
   `<runtime>/worker.lock`, mirroring `standalone/keeper.py:160`), and
   additionally that `worker_pid` is gone from `/proc` — i.e. make the test
   precondition at least as strong as the keeper's, at decision time.
2. Optionally assert in the failure message both lock states, so any future
   flip is self-diagnosing.

Deliberately not proposed: retrying the keeper call until `attention:`
appears — that would mask a genuine refusal regression behind eventually
consistent timing.

## Evidence that would confirm or refute

1. Loop this single test 50–100× on a Linux worker (DGX) and on CI; record
   flip rate. (Cannot be done on the dev Mac: the test skips there —
   verified locally, `1 skipped` for `-k killed_worker`; file is pure
   stdlib+pytest, `tests/test_keeper.py:5-18`, keeper imports
   `standalone/keeper.py:49-50`, worker stdlib-only
   `standalone/queue_worker.py:53-65`, so Mac execution is permitted but
   vacuous under the `@linux` skip at `tests/test_keeper.py:21`.)
2. Instrumented variant: at the :494 keeper call, also dump both
   `lock_held` values, `/proc/locks` raw, and worker-pid liveness from the
   test process. Flips with the pid already dead and both locks free on
   immediate re-read ⇒ test race confirmed and window sized. Flips with a
   surviving pid genuinely holding a lock ⇒ real bug (inheritance/holder),
   escalate.
3. Apply fix (1) on a branch and re-loop: flip rate → 0 over the same N
   supports the diagnosis; persistence refutes it.

## NOT verified

- No Linux execution of this test was performed in this audit (Mac run
  skips, verified above); flip frequency and the (1) vs (2) sub-mechanism
  split are unmeasured.
- The CI run's raw `/proc/locks`, scheduler state, and holder pid at the
  failure instant were not available and were not inspected.
- Kernel flock-release ordering during `SIGKILL` teardown and seq_file
  skip behaviour under concurrent removal are cited as mechanisms from
  code structure + known kernel semantics, not measured on the runner.
- Fd non-inheritance by the job child is inferred from
  `standalone/queue_worker.py:254` invoking `Popen` without `pass_fds`
  (CPython defaults), not observed for the failing run.
- Whether the keeper's `healthy:` round clearing `KEEPER_ATTENTION`
  (`standalone/keeper.py:293-294`) in this scenario matters operationally
  was out of scope and not assessed.

VERDICT: TEST-RACE — the test waits on one of the keeper's two locks, so under load the keeper legitimately still sees the other held and fail-safely prints `healthy:`.
