Read-only review complete; no files were modified or executed.

## A. Previous 20 findings

1. **PARTLY — BLOCKER.** `queue_worker.main:673-680`, `start_worker.sh:16-18`. The production launcher now passes a lock and omission fails, but `--no-gpu-lock` remains an explicit bypass, and the worker does not enforce one canonical machine-wide path. Remove the bypass from production and validate the lock identity/path centrally.

2. **PARTLY — BLOCKER.** `W2_DEPLOY_RUNBOOK.md:12-58`, worker GPU admission. Stop-the-world addresses old/new worker overlap, but `"gpu": false` still disables the machine lock without proving CPU-only execution. A CUDA command marked false can overlap a GPU job. Enforce an audited CPU-only allow-list in the worker.

3. **PARTLY — BLOCKER.** `queue_worker.active_scopes:305-315, 725-740`, `qlive.lane_scopes:68-79`. Systemd scopes supervise ordinary descendants, but unit names collide after sanitization/truncation; `systemctl` failures raise inside the queue lock; `qlive` converts failures to “no scopes”; and the heartbeat records the `systemd-run` wrapper PID, not the scoped job. Use collision-free attempt tokens, cgroup/unit identity, and fail closed on manager/query failure.

4. **PARTLY — HIGH.** `queue_worker.main:714-749`, `qrecover.py:102-170`, `start_worker.sh:18`. The lease prevents stepping over a visible `RUNNING` entry, but a normal crash after a short job can leave `RUNNING` forever: no heartbeat PID, an existing attempt directory, and no reboot evidence cause repeated recovery exit 4. A result-present entry can also return recovery exit 0 while remaining `RUNNING`, after which the worker deadlocks on its own lease. Require recovery to leave no unresolved `RUNNING` entry before startup.

5. **PARTLY — HIGH.** `qlive.death_evidence:92-108`, `qrecover.py:106-110`. Missing liveness evidence now usually refuses recovery, but “attempt directory absent” is not independent death evidence; a deleted/mislocated directory can trigger recovery. More seriously, the recorded PID is the `systemd-run` client, so its death can be mistaken for job death while the scope remains alive. Persist and query the exact cgroup/unit; treat supervisor-query failure as unknown/alive.

6. **PARTLY — HIGH.** `queue_worker.main:746-750`, `run_entry:397-400,449`, `qrecover.py:111-115`. Resolved paths and non-reused directories fix the original default-path issue for normal absolute paths. They do not make relative result paths absolute, guarantee unique IDs, or prevent shared external result paths. Use a UUID attempt ID, canonical absolute result path, and immutable attempt manifest.

7. **NOT RESOLVED — HIGH.** `qrecover.py:73-85,136-151`. Recovery still verifies only checkpoint bytes against an adjacent self-authored digest. Parent, options, source revision, and step/filename identity remain deferred outside the supplied tree. Require an atomic trainer manifest and launcher-side revalidation immediately before resume.

8. **PARTLY — HIGH.** `power_recover.sh:17-23`, `queue_worker.admission:631-653`, runbook step 8. Retiring the serial gate removes the specific startup race only if no serial-sensitive work remains. The worker does not enforce list-order serialization; it skips waiting entries and may admit later independent entries. Enforce retirement with queue validation, or restore a real gate/explicit linear dependencies.

9. **PARTLY — HIGH.** `serial_gate.py` is absent from the supplied v3 path, so its old deadlock is unreachable only if retirement is absolute. The runbook does not mechanically prevent reintroduction of the gate or `SERIAL` holds. Enforce the invariant or fix the retired gate before reuse.

10. **RESOLVED — HIGH.** `qretry.py:23-31`. Normal verdicts, preflight blocks, and dependency blocks are refused; technical failures require the technical taxonomy, and overrides are recorded. Tighten the rule further for malformed/spoofed taxonomy values and require a nonempty override reason.

11. **WRONGLY REJECTED — HIGH.** `qrelease.py:32-46`. After one release, an operator can re-hold the same entry with the same text and rerun the same gate/ledger; because the entry is `HELD`, the “already” branch is skipped and it is released again. No command/preflight/source digest or fresh token is checked. Bind a one-time hold/release token to the current entry and gate evidence.

12. **NOT RESOLVED — MEDIUM.** `qretry.py:35-40`. History still omits the prior command, resolved result path, worker host, source identity, provenance path/digest, and result payload. Store an immutable attempt record or provenance reference.

13. **PARTLY — MEDIUM.** `queue_worker.quarantine_malformed:486-512`, `qlive._job_records:110-120`. Ordinary malformed queue entries no longer crash the worker, but malformed reporting is process-local and heartbeat data is only a count. A valid JSON heartbeat containing `[]` or a scalar still makes `qlive` raise on `.get`/indexing. Use one schema validator and persist stable malformed events.

14. **RESOLVED — MEDIUM.** `queue_worker.main:686`, `QueueLock:136-148`, queue editors. The worker now resolves the queue before reads, writes, and locking, including final symlinks. Cross-queue requirement paths remain uncanonicalized, but the original final-symlink defect is fixed.

15. **NOT RESOLVED — HIGH.** `qdryrun.may_start:85-97`. Counterexample: a producer is `RUNNING` with run ID `R`, and a consumer requires that exact run ID. The producer can finish and the consumer can then start, but `req_ok()` permanently rejects it while `status[p] == RUNNING`; `may_start` omits it. Model possible terminal states while preserving the current run ID. The added exhaustive test does not include this case.

16. **PARTLY — HIGH.** `readout_check._tokens:104-131`, `token_identity:134-166`, `main:251-259`. Counters fix duplicate `(file,symbol)` counts and direct same-path self-reference is rejected. Positions are still discarded; legacy mode remains set-based; a candidate can abstain on reference-`ok` files without triggering `unverifiable`; and a copied/fabricated reference is not provenance-bound. Require position-aware independent manifests, symmetric file-status checks, abstention limits, and source/panel binding.

17. **PARTLY — HIGH.** `budget_guard.py:19-93`. Interrupted durations are now counted and stale snapshots may be charged, but unreadable peer queues still pass without valid authorization; missing/invalid snapshot timestamps do not fail closed; an entry without `started_at` is charged zero even if `RUNNING`; and malformed timestamps are silently skipped. Fail closed on missing metadata and persist validated per-attempt durations.

18. **WRONGLY REJECTED — HIGH.** `budget_guard.authorised_ceiling:47-60`. Finite bounds do not authenticate the file. Any readable JSON with a nonempty `authorised` value and a ceiling ≤500 can raise the budget; there is no owner, ledger, stage, or expiry binding. Require a signed or owner-protected, ledger-bound authorization; otherwise do not allow the file to raise the ceiling.

19. **NOT RESOLVED — MEDIUM.** `queue_powercut_e2e.py:30,66,74-76,118-181`. It still hard-codes the production trainer, does not invoke `start_worker.sh`/`power_recover.sh`, does not use `--job-scope systemd`, lacks checkpoint/queue-write cut points, and lacks `finally` cleanup. The limitation is acknowledged, not corrected.

20. **NOT RESOLVED — HIGH.** `tests/test_queue_safeguards_v3.py`. Coverage is materially broader, but it does not test scope collisions, manager disappearance, prefix/normalization collisions, result-present startup, qretry empty overrides, readout identity, peer unreadability, missing `started_at`, or actual launcher quoting/heartbeat freshness. The “exhaustive” dry-run test omits the pinned-RUNNING case.

## B. New defects and regressions

1. **BLOCKER — scope-name collisions.** `queue_worker.scope_name:329-331`, `run_command:350-354`. `foo-bar` and `foo_bar` normalize to the same lane; long run IDs are truncated; distinct IDs can therefore share a unit. If `systemd-run` fails because that unit exists, the code still finds the existing scope and kills it as a “leftover.” Use a UUID/hash unit token and never kill a unit unless ownership is proven.

2. **BLOCKER — supervisor failure is not fail-closed.** `active_scopes:305-315`, `main:707-733`, `qlive.lane_scopes:75-79`. A missing user manager, D-Bus timeout, or nonzero `systemctl` exits the worker inside the queue lock, while `qlive` returns no scopes. A dead wrapper PID can then be treated as proof that a live scoped job died. Treat query failure as “busy/unknown,” preserve `RUNNING`, and refuse recovery.

3. **HIGH — scope matching is name-only.** `active_scopes` and `lane_scopes`. The global `upbgpu-*.scope` query intentionally covers all lanes. The per-lane query can falsely match another lane after normalization collisions or an unrelated user scope with the same prefix. A raw `foo`/`foobar` prefix alone does not match because the pattern contains literal hyphens; normalization collisions are the real issue. Store exact unit names/tokens instead of rediscovering them with globs.

4. **HIGH — timeout supervision targets the wrapper.** `terminate_group:258-272`, `_run_command:361-386`. With systemd supervision, `proc.pid` is the `systemd-run` client. TERM/KILL targets its process group, not the scoped cgroup; scope cleanup depends on a later `systemctl` query that may fail. Record the scope unit and use `systemctl kill`/cgroup membership as the authoritative termination path.

5. **HIGH — legitimate descendants are killed, and failed kills can still PASS.** `run_command:350-355`, `classify/run_entry:464-477`. A command that intentionally starts a helper/daemon and exits successfully loses that helper before result reading. If scope killing fails, `left_processes` is recorded but classification can still be PASS. Require synchronous command contracts or an explicit supervised-lifetime policy, and force technical failure while any scope remains.

6. **HIGH — startup recovery can deadlock.** `start_worker.sh:18`, `qrecover.py:114-170`. `qrecover` exit 4 is retried only four times; `--assume-dead` is never used. A normal crash with no heartbeat evidence leaves no worker running. Conversely, result-present recovery returns 0 while leaving `RUNNING`, so `start_worker.sh` starts a worker that waits forever on its own lease. Make unresolved `RUNNING`/result-present states a startup refusal requiring explicit resolution.

7. **HIGH — recovery uses weak attempt evidence.** `qlive.death_evidence:96-108`, dispatch `run_id:746-750`. The UTC-aware current timestamp comparison is sound, but legacy naive timestamps are timezone-ambiguous. Absence of the attempt directory can be caused by cleanup or a wrong runtime path, not death. Store an atomic dispatch/attempt record and an exact scope token; do not infer death from directory absence alone.

8. **HIGH — run ID/provenance handling is incomplete.** `queue_worker.main:748-750`, `qretry.py:35-40`, `requirement_check:540-547`. IDs use wall clock/PID/microseconds rather than a guaranteed unique token; collision causes a worker exception and the final queue update can overwrite the dispatch ID with `None`. `qretry` clears `run_id` but leaves `result_file_resolved`; consumers pinning an old run ID intentionally will never follow a retry. Use UUIDs, preserve dispatch identity on exceptions, and record the full attempt path in history.

9. **HIGH — qretry’s predicate is broader than intended.** `qretry.py:26-31,38`. Any `FAILED` status is accepted regardless of taxonomy, and any entry with `taxonomy=TECHNICAL_FAILURE` is accepted. `--override-verdict ""` bypasses the check but is not recorded because the empty string is falsey. Require a validated status/taxonomy pair, nonempty reason, and nonempty recorded override.

10. **HIGH — qdryrun still misses valid starts.** `qdryrun.py:92-97`. A consumer pinned to the run ID of a current `RUNNING` producer is omitted even though it can start after that producer finishes. This makes the deployment runbook’s “obsolete work absent from `may_start`” check unsound. Model possible completion of running producers.

11. **HIGH — budget guard can certify incomplete accounting.** `budget_guard.py:69-90`. A missing peer queue can yield `COMPLETE` if no valid authorization exists; absent or future `snapshot_at.txt` avoids stale charging; a `RUNNING` entry without `started_at` contributes zero. Require readable, fresh, versioned peer evidence and reject invalid timestamps/metadata.

12. **HIGH — readout identity remains forgeable.** `readout_check.py:148-166,205-236`. A candidate can mark reference-`ok` files non-`ok` and avoid comparison; token positions are absent; and a copied candidate directory can serve as the reference at another path. Require symmetric status identity, position-aware manifests, and independent reference provenance.

13. **MEDIUM — malformed auxiliary state can crash recovery.** `qlive._job_records:114-119` assumes every valid JSON record is a dict; `heartbeat.json=[]` causes `.get` failure. `qrecover.py:100-111` also assumes the top-level queue is a list and a `RUNNING` entry has `command`. Validate these shapes before use and fail closed.

14. **MEDIUM — recovery writes are not fully durable.** `qrecover.py:162-166` replaces the queue without flushing/fsyncing the temporary file or parent directory. A cut during recovery can lose the lease transition. Use one atomic write helper with file and directory fsync, then test the queue-write cut point.

## C. Runbook review

1. **BLOCKER — admission race before stop-world.** `W2_DEPLOY_RUNBOOK.md:12-27`. It checks idle state before stopping the keeper. A worker can dispatch a job between the idle check and keeper/session shutdown. Stop all admission sources or acquire a machine-wide deployment lock before checking idleness.

2. **BLOCKER — installation is not transactional.** `W2_DEPLOY_RUNBOOK.md:48-50`. Individual files are installed and then verified; interruption can leave a mixed version. Stage a complete versioned tree, hash every required file, and atomically switch one release pointer only after verification.

3. **HIGH — the startup check can accept a dead startup.** `start_worker.sh` creates a tmux session even if its inner `qrecover` refuses to start the worker. Step 10 can observe a stale heartbeat from a previous worker and mistake it for a fresh one. Require a fresh heartbeat timestamp, live worker PID/arguments, and no unresolved `RUNNING` entries.

4. **HIGH — stopping tmux is not stopping the job tree.** `W2_DEPLOY_RUNBOOK.md:25-27`. A detached old job, old systemd scope, or child outside the tmux process group can survive. `qlive` is not sufficient when its supervisor query fails or the old worker has no v3 metadata. Enumerate and terminate exact worker/job cgroups and verify no campaign PIDs/scopes remain.

5. **HIGH — lingering is not a sufficient guarantee.** `W2_DEPLOY_RUNBOOK.md:16-20`. `loginctl enable-linger` is persistent and may start the user manager and user services; it does not guarantee a healthy manager or bus availability from cron. Enabling it is reasonable only after old user services are stopped, with verification of `user@UID.service`, the user bus, `systemd-run`, scope listing, and scope killing under the exact cron environment.

6. **HIGH — dry-run cleanup can miss obsolete work.** `W2_DEPLOY_RUNBOOK.md:33-44`. `may_start` is not a sound over-approximation for pinned running producers, and `may_start_if_released` inherits that miss. Do not treat absence from this field as proof that obsolete work cannot launch until the model is corrected.

7. **HIGH — CPU-only review is manual and unenforced.** `W2_DEPLOY_RUNBOOK.md:40-41`, worker GPU admission. A string review cannot prove a command never uses CUDA. Enforce a CPU-only command allow-list or require all entries to take the GPU lock.

8. **HIGH — scope verification is too weak.** `W2_DEPLOY_RUNBOOK.md:51-54`. “Exactly one matching scope” does not prove that the scope contains the intended command, belongs to the current attempt, or has no detached descendants. Check unit properties/cgroup membership and match the recorded attempt token.

9. **HIGH — first-entry timing is not proof of GPU exclusion.** `W2_DEPLOY_RUNBOOK.md:55-58`. Queue `started_at`/`finished_at` values do not detect an external GPU process, a misclassified CPU entry, a surviving scope, or a failed cleanup. Observe lock ownership, scope/cgroup state, and GPU utilization during the canary.

10. **HIGH — rollback can interrupt work and leave an incompatible queue.** `W2_DEPLOY_RUNBOOK.md:62-64`. Killing v3 sessions can leave scopes and `RUNNING` entries; restoring v1/v2 may not understand v3 fields or leases. Roll back only after cgroup termination and explicit recovery/hold of affected entries, with an atomic version switch.

11. **MEDIUM — backups are incomplete.** `W2_DEPLOY_RUNBOOK.md:28-29`. It backs up queues and tools but not run directories, runtime metadata, scopes, or lock state, and does not specify fsync/hash verification or collision-free backup names. Snapshot the complete runtime/provenance state immutably.

12. **MEDIUM — required operational tools are omitted.** Step 7 invokes `qhold.py`, while step 9 does not install or hash it; `qstat.py`, `lanes.env`, side-service scripts, and keeper configuration are also outside the verified file set. Include every executable/configuration used by the procedure.

## D. Verdict

**As supplied: do not deploy.** The stop-the-world shape is better than a rolling upgrade, and a corrected v3 would be safer than v1/v2. This code/runbook pair still has these blockers:

1. **BLOCKER — supervision/liveness:** scope collisions, wrapper-PID heartbeats, and manager-query failures can kill the wrong scope or recover a live job.

2. **BLOCKER — lease/recovery:** normal crashes can strand `RUNNING`; result-present recovery can start a worker that can never progress.

3. **BLOCKER — GPU policy:** `"gpu": false` remains an unenforced trust decision, and the lock is not mandatory in every invocation.

4. **HIGH — gate/release safety:** `qrelease` can replay an old gate against a re-held entry.

5. **HIGH — deployment validation:** `qdryrun` can miss a later valid start, so the obsolete-work check is not sufficient.

6. **HIGH — integrity/accounting:** checkpoint provenance, peer budget evidence, authorization, readout abstention/position identity, and attempt provenance remain incomplete.

7. **HIGH — runbook execution:** the idle check races with admission, installation is non-atomic, and rollback can leave scopes and incompatible queue state.

Recommendations: hold the deployment, fix the blockers above, make all queue commands use a shared attempt/provenance schema, and re-review the runbook after a failure-injection test covering manager loss, unit collision, result-present recovery, queue-write cuts, and all-lane startup.