Read-only review; no files were modified.

1. **BLOCKER — production workers do not enable GPU locking**  
   File: [`start_worker.sh:13`](/private/tmp/claude-501/-Users-gabrielemastrapasqua-source-personal-mynah-s2s/ce21cd9d-3f98-43f4-b84d-580259472f20/scratchpad/review_infra_v3/experiments/r9/start_worker.sh:13), [`power_recover.sh:22`](/private/tmp/claude-501/-Users-gabrielemastrapasqua-source-personal-mynah-s2s/ce21cd9d-3f98-43f4-b84d-580259472f20/scratchpad/review_infra_v3/experiments/r9/power_recover.sh:22), `queue_worker.main`.

   `--gpu-lock` defaults to `None`, and neither production launcher passes it. Two “v3” workers therefore only take per-lane locks and can run GPU jobs simultaneously. The test helper passes the option explicitly, so it does not catch this deployment failure.

   Correction: make an absolute machine-local GPU-lock path mandatory, pass it from both launchers, fail closed if absent, and record the resolved path in the heartbeat.

2. **BLOCKER — rolling deployment remains unsafe**  
   File: `queue_worker.main`, [`start_worker.sh:13`](/private/tmp/claude-501/-Users-gabrielemastrapasqua-source-personal-mynah-s2s/ce21cd9d-3f98-43f4-b84d-580259472f20/scratchpad/review_infra_v3/experiments/r9/start_worker.sh:13).

   The singleton locks are per lane. An old worker on lane A does not take the machine GPU lock, while a new worker on lane B does. Both can run GPU jobs concurrently. A queue entry with `"gpu": false` can also execute a CUDA command while another lane owns the GPU lock.

   Correction: do not roll lanes independently. Stop all old workers and their jobs first, then start every lane with the same v3 binary and the same absolute lock. Restrict `gpu:false` to an audited CPU-only allow-list.

3. **BLOCKER — descriptor inheritance is not equivalent to process lifetime**  
   File: [`queue_worker.py:291`](/private/tmp/claude-501/-Users-gabrielemastrapasqua-source-personal-mynah-s2s/ce21cd9d-3f98-43f4-b84d-580259472f20/scratchpad/review_infra_v3/scripts/queue_worker.py:291), `terminate_group`.

   `pass_fds` protects the direct `bash -lc` child. It does not guarantee inheritance through arbitrary job commands:

   - a Python child created with `close_fds=True` drops the lock;
   - a `nohup`/background launcher can exit after spawning a child without the descriptor;
   - `setsid` can move a process outside the worker’s process group;
   - a command can explicitly close the descriptor.

   If the escaped process drops the descriptor, another GPU job can start while it still runs. If it retains the descriptor but escapes `terminate_group`, the lock can remain held indefinitely.

   Correction: run each job in a cgroup/supervised scope and use the cgroup both for termination and liveness. Require launchers to wait for descendants; do not rely on arbitrary shell-child FD inheritance.

4. **HIGH — `RUNNING` is persisted before process creation, but restart does not recover it**  
   File: [`queue_worker.py:623`](/private/tmp/claude-501/-Users-gabrielemastrapasqua-source-personal-mynah-s2s/ce21cd9d-3f98-43f4-b84d-580259472f20/scratchpad/review_infra_v3/scripts/queue_worker.py:623), [`start_worker.sh:13`](/private/tmp/claude-501/-Users-gabrielemastrapasqua-source-personal-mynah-s2s/ce21cd9d-3f98-43f4-b84d-580259472f20/scratchpad/review_infra_v3/experiments/r9/start_worker.sh:13).

   A worker can save `RUNNING`, acquire the locks, and die before `run_entry()` calls `Popen`. The queue then contains `RUNNING` with no live job and no held locks. The keeper loop starts another worker without invoking `qrecover`; that worker can run later independent entries while the original entry remains stuck forever.

   Correction: every worker restart must perform recovery/reconciliation before admission. Alternatively, make `RUNNING` a durable lease with a dispatch token and prevent any other entry from starting while an unresolved lease exists.

5. **HIGH — `qlive` fails open when heartbeat evidence is absent**  
   File: [`qlive.py:45`](/private/tmp/claude-501/-Users-gabrielemastrapasqua-source-personal-mynah-s2s/ce21cd9d-3f98-43f4-b84d-580259472f20/scratchpad/review_infra_v3/experiments/r9/qlive.py:45), `qrecover.py`.

   If `heartbeat.json` is missing/corrupt and the surviving process came from an old worker or escaped both locks, `alive_reasons()` returns no reason and recovery resets the entry to `PENDING`, duplicating the live job. Conversely, a stale heartbeat PID reused by another process can make recovery refuse forever. The latter is conservative; the former is unsafe.

   Correction: fail closed on missing liveness evidence for any `RUNNING` entry. Store PID start-time/boot ID or, preferably, a cgroup/job token. Treat the v3 job lock as authoritative only when the worker version is known to have created and passed it.

6. **HIGH — recovery cannot find finished results in the default run directory**  
   File: [`qrecover.py:102`](/private/tmp/claude-501/-Users-gabrielemastrapasqua-source-personal-mynah-s2s/ce21cd9d-3f98-43f4-b84d-580259472f20/scratchpad/review_infra_v3/experiments/r9/qrecover.py:102), [`queue_worker.py:372`](/private/tmp/claude-501/-Users-gabrielemastrapasqua-source-personal-mynah-s2s/ce21cd9d-3f98-43f4-b84d-580259472f20/scratchpad/review_infra_v3/scripts/queue_worker.py:372).

   If a command uses the worker default `{run_dir}/results.json`, the queue only contains the literal template. A power cut after the command writes its result but before the queue update causes `qrecover.py` to miss the result and restart the entry. The completed result is then ignored; a same-second retry can also reuse the same `run_id` directory and overwrite provenance/logs.

   Correction: persist the resolved result path and a unique attempt ID when dispatching. On recovery, validate that attempt’s result before resetting the entry. Use UUID/nanosecond attempt directories and refuse to reuse nonempty run directories.

7. **HIGH — checkpoint verification is only self-consistency**  
   File: [`qrecover.py:130`](/private/tmp/claude-501/-Users-gabrielemastrapasqua-source-personal-mynah-s2s/ce21cd9d-3f98-43f4-b84d-580259472f20/scratchpad/review_infra_v3/experiments/r9/qrecover.py:130), [`run_acq3_train.sh:18`](/private/tmp/claude-501/-Users-gabrielemastrapasqua-source-personal-mynah-s2s/ce21cd9d-3f98-43f4-b84d-580259472f20/scratchpad/review_infra_v3/experiments/r9/v3/run_acq3_train.sh:18).

   Matching `sha256(checkpoint)` to a value in the adjacent JSON proves only that the index agrees with the current bytes. It does not prove that the index is authentic, that the checkpoint is complete, that its step matches its filename, or that it belongs to the same parent/options/source. The launcher later selects the lexically last checkpoint without rechecking the digest, so recovery’s one-time check can be invalidated before launch.

   Correction: use a trainer-written atomic checkpoint manifest containing step, parent/config/source identity and digest; make the launcher revalidate it immediately before loading. Otherwise quarantine the output and restart.

8. **HIGH — reboot recovery starts workers before the serial gate**  
   File: [`power_recover.sh:17`](/private/tmp/claude-501/-Users-gabrielemastrapasqua-source-personal-mynah-s2s/ce21cd9d-3f98-43f4-b84d-580259472f20/scratchpad/review_infra_v3/experiments/r9/power_recover.sh:17).

   The script never starts `serial_gate.py`. After reboot, ordinary `PENDING` entries can start before the gate is running. The GPU lock may prevent simultaneous GPU jobs, but it does not preserve serial ordering; a non-gated job can consume the machine before the first gate entry is released.

   Correction: recover and hold queues, acquire the machine gate lock, start exactly one gate, and only then start workers. Or make workers refuse serial-sensitive queues until a gate lease is present.

9. **HIGH — serial gate can deadlock and still has a race window**  
   File: [`serial_gate.py:53`](/private/tmp/claude-501/-Users-gabrielemastrapasqua-source-personal-mynah-s2s/ce21cd9d-3f98-43f4-b84d-580259472f20/experiments/r9/ops/serial_gate.py:53), `dead()`, `release_next()`.

   `dead()` only rejects final unacceptable dependencies; it releases entries whose dependencies are still `HELD` or `PENDING`. If ordered entry A depends on later ordered entry B, A is released, the worker waits on B, `busy()` remains true forever, and B is never released. `requires` is ignored entirely, so an entry can be released into a permanent `WAIT`.

   `busy()` also reads queues without locks, and `release_next()` does not recheck all queues after the scan. An old worker or another gate/order file can start work between the scan and release.

   Correction: release only when the worker’s full admission predicate—including final dependency status and `requires`—is true. Use one machine-wide gate lock and a locked, consistent queue snapshot.

10. **HIGH — `qretry.py` retries verdicts and definitive blocks**  
    File: [`qretry.py:18`](/private/tmp/claude-501/-Users-gabrielemastrapasqua-source-personal-mynah-s2s/ce21cd9d-3f98-43f4-b84d-580259472f20/scratchpad/review_infra_v3/experiments/r9/qretry.py:18).

    It refuses only `PENDING`, `RUNNING`, `PASS`, and `HELD`. A `FAIL`, verdict `INCONCLUSIVE`, preflight `BLOCKED`, missing-requirement block, or `DEPENDENCY_DEFINITIVE` entry can be reset to `PENDING` and rerun. That can restart an experiment explicitly judged not to run.

    Correction: permit retries only for `FAILED`/technical `INCONCLUSIVE` outcomes and `DEPENDENCY_RETRYABLE` dependencies. Reject verdicts and definitive blocks unless a separate, explicit override is recorded.

11. **HIGH — repeated `qrelease` can release a fresh hold under an old gate**  
    File: [`qrelease.py:27`](/private/tmp/claude-501/-Users-gabrielemastrapasqua-source-personal-mynah-s2s/ce21cd9d-3f98-43f4-b84d-580259472f20/experiments/r9/qrelease.py:27).

    The idempotence test uses only the prior `held_reason` and ledger digest. After the first release, an operator can edit the command, hold the entry again with the same text, and rerun the gate job. The tool cannot distinguish this new hold from the interrupted old release and releases the modified command without a new gate. The training preflight check is also only a substring test and can be spoofed with `echo audit_ledger.py gate ...`.

    Correction: issue a unique hold/release token bound to the current command, preflight and source digests. Require that token for idempotent replay, and execute/verify the actual gate rather than searching strings.

12. **MEDIUM — retry history is improved but not a complete attempt record**  
    File: [`qretry.py:24`](/private/tmp/claude-501/-Users-gabrielemastrapasqua-source-personal-mynah-s2s/ce21cd9d-3f98-43f4-b84d-580259472f20/experiments/r9/qretry.py:24).

    The requested result digest, artifact state, kill and verification fields are now retained. However, the history still omits the resolved command/result path, worker host, source-identity manifest/digest, result payload, and a durable provenance reference. If the registry or run directory is unavailable, the queue history cannot reconstruct the previous attempt.

    Correction: store an immutable attempt record or provenance digest/path rather than a hand-maintained subset.

13. **MEDIUM — malformed handling stops at the worker**  
    Files: [`qrecover.py:102`](/private/tmp/claude-501/-Users-gabrielemastrapasqua-source-personal-mynah-s2s/ce21cd9d-3f98-43f4-b84d-580259472f20/scratchpad/review_infra_v3/experiments/r9/qrecover.py:102), [`serial_gate.py:41`](/private/tmp/claude-501/-Users-gabrielemastrapasqua-source-personal-mynah-s2s/ce21cd9d-3f98-43f4-b84d-580259472f20/scratchpad/review_infra_v3/experiments/r9/ops/serial_gate.py:41).

    A non-object queue item makes `qrecover.py` raise at `e.get`; malformed entries make `serial_gate.py`, `qrelease.py`, and `qretry.py` raise on `e["id"]`. After a power cut, recovery then refuses to start the lane. `reported_malformed` is process-local and keyed by position/reason, while the heartbeat contains no `malformed` field despite the worker documentation claiming it does.

    Correction: use one validator/quarantine routine in every queue tool, persist a stable malformed-entry event, and expose its status/count in the heartbeat.

14. **MEDIUM — canonical queue locking is not canonical queue I/O**  
    File: [`queue_worker.py:598`](/private/tmp/claude-501/-Users-gabrielemastrapasqua-source-personal-mynah-s2s/ce21cd9d-3f98-43f4-b84d-580259472f20/scripts/queue_worker.py:598).

    The worker resolves the path only for the lock. `load_queue()` and `save_queue()` use the spelling supplied on the command line. With a final symlink such as `current.json -> archive.json`, the worker locks `archive.json.lock` but `os.replace()` replaces `current.json` itself; the worker and queue editors then operate on different files. The symlink test uses a directory symlink and misses this case.

    Correction: resolve `args.queue` before every read/write, and resolve relative order-file paths relative to the order file, not the caller’s CWD.

15. **HIGH — `qdryrun.may_start()` is unsound through hard admission blocks**  
    File: [`qdryrun.py:99`](/private/tmp/claude-501/-Users-gabrielemastrapasqua-source-personal-mynah-s2s/ce21cd9d-3f98-43f4-b84d-580259472f20/experiments/r9/qdryrun.py:99).

    Example:

    ```json
    [
      {"id":"C","status":"PENDING","requires":[{"id":"MISSING"}]},
      {"id":"D","status":"PENDING","depends":["C"],"allow_dependency_status":["BLOCKED"]}
    ]
    ```

    The real worker hard-blocks C as `NOT_ADMITTED`; on the next pass D is admissible and starts. `may_start()` leaves C as PENDING with no possible end state, so it omits D. The same defect occurs for a missing local dependency.

    It also indexes duplicate IDs before applying quarantine. With a valid first `X:PENDING` and malformed later `X:HELD`, the worker runs the first X but `may_start()` selects the held duplicate and omits X.

    Correction: model admission hard-blocks as possible terminal `BLOCKED` outcomes, apply malformed quarantine before indexing, and add exhaustive mixed-outcome tests. Uniform `worlds` are not sufficient to validate the over-approximation.

16. **HIGH — token identity can still accept fabricated evaluations**  
    File: [`readout_check.py:104`](/private/tmp/claude-501/-Users-gabrielemastrapasqua-source-personal-mynah-s2s/ce21cd9d-3f98-43f4-b84d-580259472f20/experiments/r9/v3/readout_check.py:104).

    Problems:

    - token position is discarded; identity is only `(filename, symbol)`;
    - duplicate token records collapse in a set;
    - a candidate may mark reference-`ok` files as abstained and mark reference-abstained files as `ok` with fabricated tokens; comparison then has no common `ok` files;
    - legacy mode accepts only a nonempty intersection when both sides are classified legacy;
    - schema detection happens before skipping `role:"reference"`, so a reference record without `rec` can downgrade a current file into legacy mode;
    - `--reference` is not provenance-bound and can be the candidate itself.

    Thus it still rejects many panel/host/recognition mismatches, but its token check is materially weaker than the stated identity. `abstained()` reports the problem but does not make excessive abstention fail.

    Correction: use an independently checked token manifest containing file, position and symbol; reject duplicates; require an explicit schema; bind the trusted reference to source/panel identity; and enforce an abstention policy.

17. **HIGH — budget accounting undercounts interrupted work and stale peers**  
    Files: [`budget_guard.py:20`](/private/tmp/claude-501/-Users-gabrielemastrapasqua-source-personal-mynah-s2s/ce21cd9d-3f98-43f4-b84d-580259472f20/experiments/r9/v3/budget_guard.py:20), [`qrecover.py:150`](/private/tmp/claude-501/-Users-gabrielemastrapasqua-source-personal-mynah-s2s/ce21cd9d-3f98-43f4-b84d-580259472f20/scratchpad/review_infra_v3/experiments/r9/qrecover.py:150).

    `qrecover.py` removes `started_at` and stores only an interruption timestamp. `hours()` counts current attempts and `qretry` history, but not power-cut attempts. A job that ran for six hours, was interrupted, and then retried is charged only for the retry.

    Peer accounting also passes when the peer file is unreadable unless a valid authorization file happens to be present. A readable but stale peer snapshot has no age/sequence check; finished jobs added after the snapshot are invisible. Clock-skewed future timestamps are clipped to zero.

    Correction: persist every attempt’s start/end/interruption duration; require every peer snapshot to be readable, versioned and fresh; fail closed on stale/unreadable peers and invalid timestamps.

18. **HIGH — budget authorization is not authenticated or safely validated**  
    File: [`budget_guard.py:39`](/private/tmp/claude-501/-Users-gabrielemastrapasqua-source-personal-mynah-s2s/ce21cd9d-3f98-43f4-b84d-580259472f20/experiments/r9/v3/budget_guard.py:39).

    Any readable JSON with a nonempty `authorised` string can raise the ceiling. `"Infinity"` is accepted, a negative `peer_margin_h` reduces usage, and the record is not bound to a ledger, stage, source revision or expiry.

    Correction: use a signed/owner-controlled record with finite ceiling, nonnegative margin, stage/ledger digest and expiry.

19. **MEDIUM — the power-cut E2E is narrower than its evidence claim**  
    File: [`queue_powercut_e2e.py:90`](/private/tmp/claude-501/-Users-gabrielemastrapasqua-source-personal-mynah-s2s/ce21cd9d-3f98-43f4-b84d-580259472f20/experiments/r9/v3/queue_powercut_e2e.py:90).

    It does validate a real worker, launcher and CPU trainer, but it does not validate:

    - kill during checkpoint write or rename;
    - lock files remaining on disk across a fresh boot;
    - queue write/rename durability;
    - a result already present at recovery;
    - `power_recover.sh`, `start_worker.sh`, or serial-gate startup;
    - multi-lane GPU exclusion;
    - a detached descendant;
    - the launcher from `TREE_UNDER_TEST`—the command uses the hard-coded production `R9` launcher.

    `scenario()` also lacks cleanup on exception, and pass conditions do not independently assert intermediate checkpoints, queue durability, source identity, or absence of surviving descendants.

    Correction: instrument checkpoint write/rename cut points, invoke the actual recovery scripts, test result-present and queue-write cuts, preserve/reopen lock files, compare every intermediate artifact, and clean up in `finally`.

20. **HIGH — the tests leave the principal deployment failures uncovered**  
    File: [`tests/test_queue_safeguards_v3.py`](/private/tmp/claude-501/-Users-gabrielemastrapasqua-source-personal-mynah-s2s/ce21cd9d-3f98-43f4-b84d-580259472f20/tests/test_queue_safeguards_v3.py).

    Concrete mutations that can leave this test file passing while protection is broken:

    - keep `start_worker.sh` without `--gpu-lock`; tests call `worker(..., gpu_lock)` directly;
    - restore acceptance of `PENDING` dependencies; the “PENDING” case in `test_a_waiting_status_in_the_allow_list_does_not_admit()` actually changes the dependency to `HELD`;
    - remove malformed reporting from the real worker; malformed tests call pure functions only;
    - weaken `qlive` for missing heartbeat/PID reuse; no such case is tested;
    - accept any `qretry` status; no verdict/definitive-block retry test exists;
    - accept a fresh same-text hold in `qrelease`; only the basic replay case is tested;
    - return `COMPLETE` from `budget_guard.py` or weaken `token_identity()`; neither tool is tested;
    - break `queue_powercut_e2e.py`; it is not invoked by this test file;
    - remove queue fsync or final-symlink canonicalization; neither crash point is tested.

The ordinary worker lock acquisition order itself is not the main deadlock: `QueueLock → job.lock → GPU lock` is acyclic, GPU acquisition is non-blocking, and the per-lane lock is closed if GPU acquisition fails. The unsafe paths are missing participants, detached descendants, stale recovery state, and the gate’s unlocked global scan.

Verdict: **do not deploy safeguards v3 as supplied.** The v3 worker is safer than v1/v2 only after the blockers above are corrected and the machine is upgraded stop-the-world. A safe procedure is:

1. Fix the mandatory GPU-lock wiring, cgroup/liveness handling, recovery lease, gate startup, `qdryrun`, readout and budget issues.
2. Stop every old worker, serial gate and side supervisor; drain or explicitly terminate all jobs. Do not perform a rolling lane-by-lane upgrade.
3. Back up queues and run directories. Run recovery for every lane; any exit other than the explicitly safe worker-alive case requires investigation. Resolve result-present `RUNNING` entries manually.
4. Start one canonical serial gate first, then every v3 lane with the same absolute machine-local GPU lock. Verify process arguments and heartbeat configuration.
5. Make every worker restart pass through recovery before admission.

Without that stop-the-world procedure, deploying v3 gives false confidence and is not safer than leaving a known, manually controlled setup in place.