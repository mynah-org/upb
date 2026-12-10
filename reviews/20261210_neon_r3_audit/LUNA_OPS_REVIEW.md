## 1. Verdict

Worker-2 deployment is not safe as written.

The v2 dependency pass itself terminates and normally leaves `HELD`, `RUNNING`, and completed entries unchanged. However:

- `qdryrun.py` does not simulate all outcomes or `requires` artifacts.
- Lane Y’s stale `RUNNING` entry is invisible to the dry run but becomes startable after recovery.
- The serial gate does not enforce a machine-wide one-GPU invariant.
- A dependency-blocked serial entry can be reopened as ordinary `PENDING`.

Required additional steps:

1. Stop/freeze all lane workers, serial-gate processes, retry daemons, and queue editors. Back up queues, worker code, runtime registries, and relevant output directories.
2. On lane T, hold at least these 17 possible starts:

   `R9-W1-SELECT`, all four `R9-W2-FLAT-*`, all four `R9-W2-SHUF-*`, all four `R9-W2H-FLAT-*`, and all four `R9-W2H-SHUF-*`.

   Given the dry-run coverage gaps, the safer action is to hold every current `PENDING` entry on worker 2.
3. Resolve `R9-RNG-AUDIT-Y-FLAT-V2` manually. Verify the worker and child process are dead and inspect whether its result file exists. If `qrecover.py` changes it to `PENDING`, hold both it and `R9-ACQ-SMOKE-Y-FLAT-V2`.
4. Do not restart workers while any entry remains genuinely `RUNNING` or while an old child process may still exist.
5. Fix or disable normal serial-gate operation until a host-wide GPU lock is enforced.
6. After installation, verify heartbeats, queue diffs, runtime registries, and output directories show no new starts.

## 2. Simulations

### Worker 2 lane T

```text
would_block:
R9-W1-DROP-TRAIN
R9-W1-DROP-EVAL-2000-RAW
R9-W1-DROP-EVAL-2000-EMA
R9-W1-DROP-EVAL-4000-RAW
R9-W1-DROP-EVAL-4000-EMA
R9-W1-R9-TRAIN
R9-W1-R9-EVAL-1000-RAW
R9-W1-R9-EVAL-1000-EMA
R9-W1-R9-EVAL-2000-RAW
R9-W1-R9-EVAL-2000-EMA
R9-W2-FLAT-TRAIN
R9-W2-FLAT-EVAL-HALF-RAW
R9-W2-FLAT-EVAL-FINAL-RAW
R9-W2-FLAT-EVAL-FINAL-EMA
R9-W2-SHUF-TRAIN
R9-W2-SHUF-EVAL-HALF-RAW
R9-W2-SHUF-EVAL-FINAL-RAW
R9-W2-SHUF-EVAL-FINAL-EMA
R9-W2H-FLAT-TRAIN
R9-W2H-FLAT-EVAL-HALF-RAW
R9-W2H-FLAT-EVAL-FINAL-RAW
R9-W2H-FLAT-EVAL-FINAL-EMA
R9-W2H-SHUF-TRAIN
R9-W2H-SHUF-EVAL-HALF-RAW
R9-W2H-SHUF-EVAL-FINAL-RAW
R9-W2H-SHUF-EVAL-FINAL-EMA

would_reopen: []
would_start:
R9-W1-SELECT
R9-W2-FLAT-TRAIN
R9-W2-FLAT-EVAL-HALF-RAW
R9-W2-FLAT-EVAL-FINAL-RAW
R9-W2-FLAT-EVAL-FINAL-EMA
R9-W2-SHUF-TRAIN
R9-W2-SHUF-EVAL-HALF-RAW
R9-W2-SHUF-EVAL-FINAL-RAW
R9-W2-SHUF-EVAL-FINAL-EMA
R9-W2H-FLAT-TRAIN
R9-W2H-FLAT-EVAL-HALF-RAW
R9-W2H-FLAT-EVAL-FINAL-RAW
R9-W2H-FLAT-EVAL-FINAL-EMA
R9-W2H-SHUF-TRAIN
R9-W2H-SHUF-EVAL-HALF-RAW
R9-W2H-SHUF-EVAL-FINAL-RAW
R9-W2H-SHUF-EVAL-FINAL-EMA
```

### Worker 2 lane Y

```text
would_block: []
would_reopen: []
would_start: []
running_now: R9-RNG-AUDIT-Y-FLAT-V2
pending_now: 1
```

If the stale `RUNNING` entry is first recovered to `PENDING`, the simulation becomes:

```text
would_start:
R9-RNG-AUDIT-Y-FLAT-V2
R9-ACQ-SMOKE-Y-FLAT-V2
```

### Worker 1 before deployment

The side effect is reproduced: `R9-W1-SELECT` becomes admissible after its dependencies are reconciled.

```text
would_reopen: []
would_start:
R9-W1-SELECT
R9-W2-HYBRID-TRAIN
R9-W2-HYBRID-EVAL-HALF-RAW
R9-W2-HYBRID-EVAL-FINAL-RAW
R9-W2-HYBRID-EVAL-FINAL-EMA
R9-W2-ATOMIC-TRAIN
R9-W2-ATOMIC-EVAL-HALF-RAW
R9-W2-ATOMIC-EVAL-FINAL-RAW
R9-W2-ATOMIC-EVAL-FINAL-EMA
R9-W2H-HYBRID-TRAIN
R9-W2H-HYBRID-EVAL-HALF-RAW
R9-W2H-HYBRID-EVAL-FINAL-RAW
R9-W2H-HYBRID-EVAL-FINAL-EMA
R9-W2H-ATOMIC-TRAIN
R9-W2H-ATOMIC-EVAL-HALF-RAW
R9-W2H-ATOMIC-EVAL-FINAL-RAW
R9-W2H-ATOMIC-EVAL-FINAL-EMA
```

The after-deployment snapshot shows `R9-W1-SELECT` as `FAILED`, with 26 entries `BLOCKED`.

## 3. Defects

### BLOCKER

- **Serial gate does not enforce one GPU globally — CONFIRMED.**  
  `queue_worker.py:128-144,519`, `serial_gate.py:50-78`, `start_worker.sh:13`. Workers are singleton only per queue/runtime, while several lane workers run independently. `busy()` ignores ordinary `PENDING` entries and `release_next()` does not re-check global idleness. Two gate instances can also release two entries. A SERIAL job on lane A can therefore run beside an ordinary job on lane B.  
  Minimal fix: one host-wide lock shared by every worker and the serial gate, held across the idle check and release; or one machine-level scheduler.

- **A reopened serial entry loses effective gate protection — CONFIRMED.**  
  `queue_worker.py:461-474`, `serial_gate.py:82-89`. A gate-released entry retains `gate: released_by_gate:SERIAL` when v2 changes it `PENDING → BLOCKED → PENDING`. The gate counts only `HELD` entries, so it can exit. The worker then admits the reopened entry without a gate process.  
  Minimal fix: convert a gate-marked entry back to `HELD` when blocked and require a fresh gate release, or make the gate marker a validated host-wide lease that the worker must hold.

- **`readout_check.py` can accept a fabricated evaluation — CONFIRMED.**  
  `readout_check.py:41-84`. It does not require the expected scorer keys, panel identity, unique filenames, token identity, valid score contents, or recognition item identity. For example, an evaluation with duplicated dummy records, 100 lines containing `{"judged_marked": false}`, arbitrary nonempty probe cells, score targets with only `status: "ok"`, and 188 duplicated `{"ref": true, "hyp": []}` items can pass.  
  Minimal fix: validate schemas, required scorer names, expected IDs, uniqueness, score payloads, reference/hypothesis types, and panel membership.

### HIGH

- **`admission()` accepts waiting dependencies if explicitly listed in `allow_dependency_status` — CONFIRMED.**  
  `queue_worker.py:408-424,477-490`. Reconciliation treats `PENDING`, `RUNNING`, and `HELD` as waiting, but `admission()` only tests membership in the allow-list. A dependent with `allow_dependency_status: ["RUNNING"]` can start beside a running dependency; a stale `RUNNING` dependency after reboot is a concrete case.  
  Minimal fix: always reject waiting statuses before applying the allow-list; only final statuses may be accepted.

- **`qdryrun.py` does not cover all possible outcome branches — CONFIRMED.**  
  `qdryrun.py:21-40`. It simulates only `FAILED` and `PASS`. A dependent accepting `FAIL`, `INCONCLUSIVE`, or `BLOCKED` is reported as blocked even though the worker can produce those statuses and then admit it. It also records `would_block`/`would_reopen` only from the `FAILED` branch.  
  Minimal fix: simulate every terminal status, including preflight BLOCKED, verdict FAIL, technical INCONCLUSIVE, timeout, and resource kill.

- **`qdryrun.py` does not simulate `requires` artifact transitions — CONFIRMED.**  
  `qdryrun.py:37-40`, `queue_worker.py:368-401`. A simulated producer changes only `status`; it does not update `artifact_state`, `run_id`, or `result_sha256`. It can both miss a consumer that becomes `READY` and over-report one using stale artifact fields.  
  Minimal fix: model producer records explicitly, or conservatively treat every `requires` chain as unsafe and hold it.

- **Stale `RUNNING` recovery can duplicate a still-live child — CONFIRMED risk.**  
  `qrecover.py:74-120`, `power_recover.sh:16-19`. `qrecover.py` checks only the worker lock, not the child process group. If the worker died but its detached child remains, qrecover changes the entry to `PENDING` and the restarted worker can launch a duplicate. For lane Y, the command is not recognized as a resumable trainer and its one-level output directory is left in place.  
  Minimal fix: record and verify child/process-group liveness before changing `RUNNING`; otherwise leave it for human resolution.

- **`qrelease.py` can bypass an entry’s actual gate — CONFIRMED.**  
  `qrelease.py:24-33`. It checks only `HELD`, a reason prefix, and a passing gate file. It does not verify that the entry’s preflight names that gate or that the hold is a ledger hold. A SERIAL-held entry can be released with any passing stage gate and starts without a serial marker; an entry with a malformed/missing gate preflight can likewise be released.  
  Minimal fix: bind each hold to an explicit gate identity and have the worker revalidate the gate before admission; use exact reason matching.

- **`requires` blocks are not reopened after producer recovery — CONFIRMED liveness defect.**  
  `queue_worker.py:368-401,477-498,536-540`. A failed producer causes the consumer to be hard-blocked by `admission()`, without `blocked_origin: dependency`. Retrying the producer leaves the consumer permanently `BLOCKED`; a second manual retry is required. Cross-queue requirements are also read without locking the producer queue.  
  Minimal fix: record `blocked_origin: requires`, re-evaluate after producer recovery, and use a version/digest-checked multi-queue protocol.

- **Recovery validation does not cover the queue’s actual `qrecover.py` path — CONFIRMED coverage gap.**  
  `run_acq3_train.sh:17-26`, `qrecover.py:97-114`, `run_acq3_cpu_powercut.sh:41-50`. The power-cut scripts rerun the same launcher, while qrecover does not recognize `v3/run_acq3_train.sh` as resumable and may move `runs/X/train` aside. The queue path therefore restarts from scratch rather than proving bit-identical resume.  
  Minimal fix: add a real queue/qrecover interruption test and decide explicitly whether moving aside or resuming is required.

- **Checkpoint selection can choose an unverified `.pt` file — CONFIRMED.**  
  `run_acq3_train.sh:19-22`. Recovery selects the lexically last `checkpoint_*.pt`, without validating its checkpoint index or hash. A torn or corrupt high-numbered file can be selected.  
  Minimal fix: use the same verified index/hash logic as `qrecover.py:newest_checkpoint()`.

- **`payload_compare.py` does not compare nested optimizer-state keys — CONFIRMED.**  
  `payload_compare.py:21-23`. It checks outer optimizer state IDs but iterates only keys from the first checkpoint. An extra nested optimizer field in the recovered checkpoint is ignored. The scripts also compare only checkpoint 6 and selected log/result fields.  
  Minimal fix: compare nested key sets recursively and compare every checkpoint, `results.json`, provenance, and recovery metadata required by the claim.

- **Audit evidence can be stale or from another revision — CONFIRMED.**  
  `audit_ledger.py:103-166`, `records/AUDIT_LEDGER.json:87-109`. `record` evidence receives only a status check; there is no source digest, timestamp/freshness, or provenance validation. Repository evidence checks only a self-reported `git_commit` string (`audit_ledger.py:137-140`). Parameterized tests are accepted if any matching prefix instance appears (`:163-166`). A copied `COMPLETE` record or one parameterized test instance can therefore satisfy the gate.  
  Minimal fix: require source/tree digests and signed/generated manifests for every evidence kind, enforce freshness, and enumerate every parameter instance.

### MEDIUM

- **Worker registry history is not transactionally coupled to queue state — CONFIRMED.**  
  `queue_worker.py:545-553,575-579`. The queue is saved before the registry append. A crash in between leaves a blocked/completed queue entry with no registry event. Normal operation produces one line, but events can be lost.  
  Minimal fix: use an outbox/event ID recorded in the queue and replay it on restart, or transactionally reconcile queue and registry.

- **`qretry.py` drops forensic fields — CONFIRMED.**  
  `qretry.py:20-29`. Retry history omits `result_sha256`, `artifact_state`, `killed`, `verified`, verifier report, and source/preflight details.  
  Minimal fix: archive the complete prior attempt or copy all attempt fields into `history`.

- **Relative lock paths do not match the worker’s canonical lock path — CONFIRMED.**  
  `queue_worker.py:113-125`, `qhold.py:9-24`, `qretry.py:10-42`, `qrelease.py:20-38`, `serial_gate.py:64-77`. The worker resolves the queue path; the tools use the argument verbatim. Running the worker with `/tmp/q.json` and `qhold.py q.json ...` can use different lock files.  
  Minimal fix: resolve paths centrally in every tool.

- **Malformed/legacy entries can be stranded or crash admission — CONFIRMED.**  
  `queue_worker.py:364-365,431-433,477-484`. Missing `id` raises `KeyError`; missing `status` is treated as `PENDING` by reconciliation but skipped by admission. A legacy `FAILED` entry without taxonomy is classified as definitive rather than retryable.  
  Minimal fix: validate queue schema before admission and define a conservative legacy normalization policy.

- **Dependency cycles terminate but remain permanently `PENDING` — CONFIRMED.**  
  `queue_worker.py:413-455,477-498`. `A depends B; B depends A` never reaches a final status and is never diagnosed.  
  Minimal fix: detect cycles/SCCs and block them with an explicit configuration error.

- **Serial gate’s default allow-list disagrees with the worker — CONFIRMED.**  
  `serial_gate.py:42-47` uses `["PASS"]`; the worker default at `queue_worker.py:72` also accepts `FAIL`, `INCONCLUSIVE`, and several `COMPLETE_*` statuses. A released entry behind `FAIL` can be considered dead by the gate while still admissible to the worker, allowing the gate to release the next entry.  
  Minimal fix: share one dependency/admission implementation.

- **Power recovery is not fail-closed — CONFIRMED.**  
  `power_recover.sh:7,16-19`. `set -e` is absent, so a failed `qrecover.py` does not prevent `start_worker.sh`.  
  Minimal fix: check every recovery result and abort the lane restart on failure.

- **Power-cut validation misses key scenarios — CONFIRMED coverage gap.**  
  `run_acq3_cpu_powercut.sh:41-54`, `run_acq3_cpu_powercut_last.sh:19-50`. It does not kill during checkpoint write/rename, perform two recoveries on the same directory, test qrecover, or fully compare results and intermediate checkpoints.  
  Minimal fix: add those interruption points and compare the complete artifact tree.

## 4. Audit-ledger review

`audit_ledger.py check records/AUDIT_LEDGER.json` reports the ledger structurally consistent with 116 findings. Its ordinary unresolved-finding logic is correct: `OPEN`, `CONFIRMED`, `PATCHED`, and `DEFERRED` findings block a stage.

The problem is classification and evidence strength:

- `NA-I10` (`records/AUDIT_LEDGER.json:1100-1124`) is marked `VERIFIED` using CPU evidence for a GPU-only uncertainty. `OWN-14` explicitly admits the GPU defect is not excluded. Downgrade to `DEFERRED` or `CONFIRMED` and keep it blocking `R10_RELEASE`.
- `NA-I12a` (`:1127-1143`) and `NQ-F10b` (`:1516-1535`) describe the active serial-gate race but do not block any stage. They should be HIGH/BLOCKER and block worker-2 deployment or `R10_RELEASE`.
- `NA-D05` and `LU-02` (`:2149-2168`) describe an unresolved worker deployment defect, including a BLOCKER-level finding, but have `blocks: []`. They should block the relevant release/deployment stage until worker 2 is upgraded safely.
- `NA-I12b` (`:1146-1162`) defers missing artifact verification with a procedural mitigation. It should be escalated if artifact completeness is part of the release contract.
- `NA-I12c` (`:1165-1184`) overstates `readout_check.py` as validating every evaluation. Reopen it or add a new BLOCKER for the false-green cases above. `OWN-18` is valid only for the text-vs-integer scorer-code regression, not for overall checker soundness.
- `OWN-20` (`:2949-2972`) claims `qdryrun.py` covers “both outcomes of every started entry.” That is false for `FAIL`, `INCONCLUSIVE`, `BLOCKED`, and `requires`; reopen the verification or add a new blocking finding.
- `LU-05` (`:2223-2245`) should be reopened because the payload comparator misses nested optimizer keys.
- `OWN-17` (`:2880-2896`) correctly identifies that repository evidence is produced elsewhere, but its mitigation is only a declared commit string. Escalate it and require a source-tree digest or worker-local execution.

The record evidence listed in `records/AUDIT_LEDGER.json:87-109`—including `ENDPOINTS`, `BRIDGE-ENTRIES`, and `READOUT-A4K`—has no source or freshness check in the gate. Those records should not independently close blocking findings until provenance is enforced.

## 5. Recovery and readout conclusions

- The launcher’s CPU tests demonstrate several useful same-launcher recovery cases, but not full queue recovery or all atomic-write interruption points.
- `qrecover.py` will likely turn the stale lane-Y entry into `PENDING` if its absolute result file is absent, leaving output in place. The new worker can then rerun it.
- `readout_check.py` catches emptiness, malformed JSON, count mismatches, missing frame counts, nonzero scorer codes, and low scored counts, but it does not establish that the evaluation is semantically the expected evaluation.