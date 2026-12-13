# 1. UNDERSTANDING

- UPB aims for one shared phonetic backbone that acquires, retains, composes, and reuses phonetic capabilities across languages and speakers without per-language models or inference modules (`AGENTS.md:5-22`).
- Track S is supervised model evolution; Track C studies composition, sequential acquisition, and causal mechanisms (`AGENTS.md:11-22`).
- The public product is `pocket-tts-upb` v0.1.0; the staged G1/v0.2.0 preview has not been uploaded (`docs/RELEASE_REGISTRY.md:5-15`).
- Release is blocked by owner listening/approval and the exact-file publication decision; G2 is not eligible (`STATE.md:161-168`; `docs/RELEASE_PROCESS.md:14-21`).
- The candidate contains 39 staged files and has a recorded hash, but the listening pack is not served from a documented location (`STATE.md:91`; `releases/v0.2.0-preview.1/DECISION.md:97-99`).
- Last recorded worker state: `dgx` was running Track S, most recently `SA-n2c-K0Xc-TRAIN`; `dgx2` was running the `A0B0` Track C chain and then its EMA readout (`STATE.md:6-15,87`).
- This is not a live observation: the repository contains conflicting timestamps and I did not contact either worker.
- The worker checkouts were recorded as `3068d54` and `ef1cb71`, with main ahead and fixes not installed (`STATE.md:78-83`; `docs/PINS.md:10-18`).
- The hard cumulative budget is 180 GPU-hours; 140 is a soft cap. Above the soft cap requires a written scientific reserve; the hard cap is fail-closed (`STATE.md:136-156`; `PLAN.md:11`).
- Every substantive trainer, evaluator, recovery, or data-selection change requires independent review before authoritative results (`AGENTS.md:51-67`; `docs/REVIEW_POLICY.md:3-17`).
- GPU evidence must come from workers; development-machine CPU tests do not establish GPU correctness (`AGENTS.md:69-84`; `docs/testing.md:3-27`).

# 2. FIRST DAY PLAN

All commands below are future commands. None was run during this read-only handover.

1. **Establish the repository baseline — READY**

   Machine: development checkout.

   ```sh
   git status --short
   git log -5 --oneline --decorate
   ```

   This is the prescribed start (`AGENTS.md:86-90`). Success is a known HEAD and an explicit inventory of dirty/untracked files. The current checkout has three untracked files, so I would preserve them and avoid treating the tree as clean. If status cannot be read, stop: no deployment, commit, or authoritative result.

2. **Reload the current state, plan, pins, and ledger summary — READY**

   Machine: development checkout.

   ```sh
   sed -n '1,500p' STATE.md
   sed -n '1,140p' PLAN.md
   sed -n '1,40p' docs/PINS.md
   sed -n '1,40p' reviews/20261210_neon_r3_audit/AUDIT_LEDGER.md
   ```

   The required reading order is specified in `AGENTS.md:86-90` and `STATE.md:316-330`. Success is a current state plus canonical pins and ledger summary. If any file is absent, the handover is incomplete and no gate can be trusted. The ledger must not be rebuilt in this read-only session.

3. **Check both workers before relying on “running” claims — BLOCKED**

   Machine: `dgx`, then `dgx2`.

   The repository gives the required commands:

   ```sh
   date -u
   python3 ~/upb/experiments/r9/qstat.py ~/upb-runtime/queues/standalone.json
   tail -3 ~/upb-runtime/worker/standalone/keeper_cron.log
   nvidia-smi
   crontab -l | grep upb-keeper
   ```

   (`STATE.md:74-77`). Success is a recent timestamp, queue state, keeper activity, GPU occupancy, and cron entry. Failure means the worker is not considered live. This is blocked for the present task because worker contact was expressly prohibited. The aliases `dgx` and `dgx2` are documented, but the repository does not establish that the current shell has valid SSH credentials/configuration (`docs/dgx.md:3-5`).

4. **Check queue age and keeper expiry — READY for inspection, BLOCKED for recovery**

   Machine: each worker.

   ```sh
   python3 ~/upb/experiments/r9/qstat.py ~/upb-runtime/queues/standalone.json
   tail -50 ~/upb-runtime/worker/standalone/keeper_cron.log
   ```

   Queue launch and status syntax is in `docs/STANDALONE.md:20-26`; the eight-hour expiry requirement is in `AGENTS.md:108-116`. Success means pending entries, running entry, queue-worker start time, and keeper restarts are visible. If the queue is empty while reviewed work is pending, the exact fallback start command is `bash ~/upb/standalone/start_worker.sh` (`STATE.md:241-248`). The live/watch activation command itself is not documented, so recovery beyond the fallback is BLOCKED.

5. **Check disk headroom — BLOCKED**

   Machine: each worker.

   ```sh
   python3 tools/storage/lifecycle.py guard OUT.json NEED_GIB
   ```

   This is the documented storage guard (`docs/storage.md:33-38`); the minimum free-space rule is at least 100 GB (`AGENTS.md:79-84`). Success is a guard result above the reserve. Failure means no new queue entry and no large readout. The exact `OUT.json` location and `NEED_GIB` value for this campaign are not registered, and the workers cannot be contacted in this turn.

6. **Inspect keeper latches and recovery markers — READY for inspection, BLOCKED for live correction**

   Machine: each worker.

   ```sh
   cd ~/upb && . standalone/env.sh
   tail -50 "$UPB_RUNTIME/worker/standalone/keeper_cron.log"
   test -e "$UPB_RUNTIME/worker/standalone/KEEPER_ATTENTION" && echo attention
   test -e "$UPB_RUNTIME/worker/standalone/KEEPER_STOP" && echo stopped
   ```

   The documented indicators and recovery sequence are in `docs/STANDALONE.md:162-188`. Success is a healthy keeper log with neither latch. If attention is present, inspect `qlive.py`, `qrecover.py`, and the heartbeat before moving anything aside. A live switch/activation command is missing; therefore correction is BLOCKED even though detection is specified.

7. **Recompute the budget before admitting any work — BLOCKED**

   Machine: each worker, then development checkout for queue decisions.

   ```sh
   cd ~/upb && . standalone/env.sh
   python3 standalone/budget.py 0 /tmp/budget.json
   cat /tmp/budget.json
   ```

   The command and the committed-hours calculation are specified in `STATE.md:148-153` and the guard policy in `STATE.md:136-156`. Success is consumed, committed, hard ceiling, and soft ceiling. Above 140 requires a preregistered scientific reserve; at or above 180, refuse. The current worker budget cannot be verified without worker contact.

8. **Audit the C1b entries before opening any table — BLOCKED**

   Machine: the worker that owns the C1b readout.

   ```sh
   python3 experiments/nc1/audit_entries.py OUT.json SINCE_UTC_ISO SA-c1b-
   python3 experiments/nc1/audit_pairs.py PAIRS.json
   ```

   The first command’s syntax is from `experiments/nc1/audit_entries.py:6`; the requirement to audit before reading tables is explicit in `reviews/20261213_audit/AUDIT.md:3-14,159-179`. Success means every relevant entry is `VERIFIED`, with no failed, reused, incomplete, or unverified artifact. The exact C1b prefix, UTC start time, output paths, and whether the pair audit applies to this raw-only arm are not registered. That makes this action operationally BLOCKED.

9. **Read the marker and C1b tables — BLOCKED**

   Machine: the readout worker.

   ```sh
   test -s "$UPB_RUNTIME/exp/nc1/logs/c1b.DONE"
   sed -n '1,100p' "$UPB_RUNTIME/exp/nc1/logs/c1b.DONE"
   ls -l "$UPB_RUNTIME/exp/nc1/tables"/c1b_*
   ```

   The chain promises that `DONE` is written only after expected files and steps pass (`experiments/nc1/readout_arms.sh:1-12,43-53`). Success is a complete marker plus the exact seed-3/seed-4 tables, provenance, parent rows, and calibrated token files. Failure requires rerunning the chain with `readout_arms.sh`, but the exact spec paths, time limit, tag, and arm arguments are missing. The table naming convention is also generated dynamically by `analyze.sh`, not registered as a stable manifest.

10. **Apply the registered and amended four-seed rules — BLOCKED**

    Machine: development checkout after worker artifacts are copied or made available.

    I would open `docs/NEXT_CYCLE.md:237-258,288-374`, the C1 reconciliation, parent tables, and all four seed tables. Success is a complete per-seed record plus a separately labelled registered verdict and amended verdict. No command or controlled form for writing that verdict is documented. The repository also says calibrated re-scoring must precede follow-up decisions (`docs/NEXT_CYCLE.md:371-374`), but does not identify the exact re-score command or required fixtures. Therefore the action is scientifically specified but procedurally BLOCKED.

11. **Run the pure trainer-branch tests — READY**

    Machine: development checkout only.

    ```sh
    python3 -m pytest -q tests/test_resume_checks.py
    ```

    This follows `AGENTS.md:93-94` and the branch status in `STATE.md:184-196`. Success is all pure resume-check tests passing. Failure means the branch remains unreviewable; I would inspect the failing test and source without changing unrelated work. Torch tests must be run through the worker CPU wrapper, not here (`docs/testing.md:3-16`).

12. **Request review, then deploy or queue only after all gates — BLOCKED**

    Machine: review environment, then the relevant worker.

    The implementation review command is:

    ```sh
    REVIEW_MODEL='opencode/muse-ember-1.1-free#max' \
      tools/review/opencode_review.sh WORKSPACE PROMPT.md OUT_PREFIX
    ```

    (`STATE.md:92-100`; `docs/agent-workflow.md:20-45`). Success is an independent review of the actual source and tests, with reconciliation and ledger status updated. Deployment requires an idle boundary, staged worker tree, review approval, tests, and GPU evidence. The exact deployment command, stage identifier, rollback procedure, and next reviewed queue entry are not all specified. I would not use `git pull` inside a running job (`docs/STANDALONE.md:20-26`).

# 3. ONE READOUT END TO END

Target: the plain joint holdout, C1 seeds 3 and 4, producing the four-seed standing verdict.

## A. Start from the marker

1. On the owning worker, confirm `c1b.DONE` exists and read it. The script’s contract says `DONE` is written only after every requested arm passes and expected files exist (`experiments/nc1/readout_arms.sh:1-12,43-53`).

2. Do not treat the marker as evidence by itself. The audit policy says to inspect produced artifacts, not queue state or a `DONE` marker (`reviews/20261213_audit/AUDIT.md:3-14`).

3. **Guessing:** the repository does not give the exact C1b marker path, tag-to-table mapping, or immutable manifest tying `c1b.DONE` to seeds 3 and 4.

## B. Run the audit first

1. Run the entry audit using the documented syntax:

   ```sh
   python3 experiments/nc1/audit_entries.py OUT.json SINCE_UTC_ISO SA-c1b-
   ```

   (`experiments/nc1/audit_entries.py:6-20,365-418`).

2. Run the pair audit required by the readout checklist:

   ```sh
   python3 experiments/nc1/audit_pairs.py PAIRS.json
   ```

   (`reviews/20261213_audit/AUDIT.md:159-179`; `STATE.md:177-181`).

3. Accept numbers only from entries marked `VERIFIED`. The audit is an execution/provenance audit, not a scientific validity decision (`reviews/20261213_audit/AUDIT.md:23-45`).

4. **Guessing:** C1 is a raw-only arm, but the repository does not state whether the raw-only C1 readout should have a raw/EMA pair audit. It also does not register the C1b entry prefix, start time, or output destinations.

## C. Open the required artifacts

I would open:

- the C1b marker and log;
- the C1b seed-3 and seed-4 token files;
- the joint tables produced by `analyze.sh`;
- the parent baseline tables;
- the C1b specification and queue entries;
- the audit JSON files;
- the calibrated re-score outputs, if they exist.

The analysis script generates `zx`, `sx`, `hx`, and `qx` tables, but the exact timestamped filenames are not fixed in the readout protocol (`experiments/nc1/analyze.sh`; `experiments/nc1/readout_arms.sh:34-53`).

For every seed I would record:

- target zˤ marked, decoded, and joint counts;
- target sˤ marked, decoded, and joint counts;
- plain-z kept count and twin false alarm;
- plain-s kept count and twin false alarm;
- q recognition and plain-k false alarm;
- alignment coverage;
- cap and missing-sample counts;
- parent and real-speech comparison rows.

This is required because recall alone is insufficient (`AGENTS.md:51-58`).

## D. Apply the registered gate

The original C1 gate uses the existing coverage, stopping, twin, and seen-q requirements (`docs/NEXT_CYCLE.md:237-258`).

For the two-seed reading already recorded:

- PXZS1 z joint: `70/115`;
- PXZS2 z joint: `81/112`;
- mean z joint: `75.5`;
- PXZS1 s joint: `19/57`;
- PXZS2 s joint: `22/55`;
- mean s joint: `20.5`;
- PXZS2 plain-s kept: `33/33`, below the registered `36` threshold.

Those existing results are recorded in `docs/NEXT_CYCLE.md:315-343`. The registered two-seed outcome was therefore `NOT READABLE`, despite meeting the outcome-A mean thresholds.

For the four-seed registered verdict:

1. Combine seeds 1–4 using the same registered rules.
2. Require every verified seed to pass the registered gate.
3. Do not replace the registered verdict if a seed fails.
4. The repository explicitly states that a verified gate failure yields `NOT READABLE` with no fallback (`docs/NEXT_CYCLE.md:288-304`).

Therefore, based on the already documented PXZS2 failure, the registered four-seed verdict remains `NOT READABLE` even if seeds 3 and 4 individually pass. Their numbers still must be read and recorded.

## E. Apply the amended gate separately

The amendment is a second, labelled verdict, not a replacement (`docs/NEXT_CYCLE.md:345-370`).

For each seed:

- plain-s kept must be at least parent minus 5;
- plain-z kept must be at least parent minus 3;
- the McNemar non-degradation test must have `p > .05`;
- leakage limits remain unchanged;
- G0, G1, and G3 remain unchanged.

For the four-seed aggregate:

- mean plain-s preservation must be at least parent minus 2.5;
- mean plain-z preservation must be at least parent minus 1.5;
- the leakage limits remain `≤4/45` for plain s and `≤5/24` for plain z.

The parent q count must be established before applying G3. C1-F’s flat-parent rule must not be silently substituted for this parent-referenced C1 rule (`docs/NEXT_CYCLE.md:345-370,376-415`).

## F. Determine outcome only after gates

Only after the relevant gate has passed would I classify the four-seed result:

- outcome A requires the joint and per-seed thresholds;
- outcome B is the specified failure regime;
- C1 is the stronger-composition outcome;
- C2 is the residual outcome when gates pass but A/C1 do not.

The outcome definitions and thresholds are in `docs/NEXT_CYCLE.md:237-258`.

## G. Record the result

I would update:

1. The dated readout/audit note, including artifact hashes and audit result.
2. `STATE.md`, C1 readout status and next action.
3. `PLAN.md`, the C1 decision tree and follow-up status.
4. `FINDINGS.md`, only if the result supports an evidence-backed claim.
5. `docs/NEXT_CYCLE.md`, appending both the registered four-seed verdict and the separately labelled amended verdict.
6. The audit ledger source, then rebuild the generated ledger if findings changed (`AGENTS.md:99-101`).

**Guessing remains at the recording step:** no canonical row identifiers, verdict file schema, exact C1 output path, or command for recording the manual amended verdict is specified. The repository also does not state whether the staged release capability matrix should be changed by this readout.

# 4. ONE IMPLEMENTATION TASK END TO END

Task: wire the checks on branch `trainer-rev8a` into the trainer.

## Changes specified by the documents

1. In `upbn/acquire3.py`, bind resumed training to:

   - donor and donor-development manifest hashes;
   - replay and replay-development manifest hashes;
   - tokenizer hash;
   - effective-pool digest.

   Legacy checkpoints missing those fields must refuse to resume. The check must happen before model creation and before the first destructive write (`TRAINER_PATCH_SPEC.md:17-50`).

2. Validate checkpoint ancestry:

   - sibling checkpoint index exists;
   - recorded step and hash match;
   - no later checkpoint exists;
   - an existing output path is never silently reused;
   - save results include `last_checkpoint_sha256`.

   (`TRAINER_PATCH_SPEC.md:17-62`).

3. Refuse invalid effective pools after filtering/capping, while allowing legitimate zero-share requests. Guard every draw request (`TRAINER_PATCH_SPEC.md:66-102`).

4. Check gradient finiteness before `optimizer.step()` and parameter/EMA finiteness before save or result publication (`TRAINER_PATCH_SPEC.md:66-102`).

5. Hash the exact parsed source bytes used by `build_dose`, not merely the source path or nominal receipt (`TRAINER_PATCH_SPEC.md:106-157`).

6. Add save-path timing and memory telemetry, while keeping optional telemetry separate from correctness checks (`TRAINER_PATCH_SPEC.md:158-167`).

7. Preserve existing objective suites and add fail-before/pass-after tests. The required named tests include:

   - `test_resume_input_problems_bind_manifests_tokenizer_and_pool_digest`
   - `test_resume_behind_a_later_checkpoint_in_the_tree_is_refused`
   - `test_existing_checkpoint_problem_refuses_reuse`
   - `test_empty_pool_problems_refuse_positive_requests_and_allow_zero_share`
   - `test_stratified_quota_zero_is_caught_as_empty_replay`
   - `test_nonfinite_gradient_norm_refused_before_optimizer_step`
   - `test_finite_state_problem_detects_nan_parameter`

   (`TRAINER_PATCH_SPEC.md:52-62,66-102`).

## Tests and verification

- Run pure tests on the development checkout using the named pytest command (`AGENTS.md:93-94`).
- Run torch tests through `$STAGE/cpu.sh` on a worker (`AGENTS.md:69-78`; `docs/testing.md:13-16`).
- Add mutation tests that actually break each failure mode; a surviving mutation is a missing test (`AGENTS.md:63-65`).
- Test incomplete checkpoints, NaN gradients, NaN parameters, invalid pools, stale sibling checkpoints, existing paths, missing manifests, and altered receipt bytes.
- Test recovery/atomicity separately from trainer correctness.

## Review request

I would request an independent implementation review after the source and tests are complete:

```sh
REVIEW_MODEL='opencode/muse-ember-1.1-free#max' \
  tools/review/opencode_review.sh WORKSPACE PROMPT.md OUT_PREFIX
```

The reviewer must read the actual source and tests in an exported workspace, not a summary (`docs/agent-workflow.md:20-45`). The review prompt must require:

- fail-before/pass-after evidence;
- adverse and missing-data cases;
- compatibility behavior for legacy checkpoints;
- CPU and GPU integration evidence;
- retrospective impact analysis;
- explicit review status and unresolved findings.

A second reviewer is required for a high-risk trainer/recovery change; agreement does not itself establish verification (`AGENTS.md:63-67`; `docs/REVIEW_POLICY.md:19-45`).

## Deployment conditions

Deployment requires:

- the complete revision A implementation;
- passing pure and worker tests;
- independent review and reconciliation;
- measured end-to-end overhead below 2%;
- revision B recovery-writer/policy implementation separately reviewed;
- CPU tensor equality after three kill points;
- GPU deterministic/recovery evidence over the required six seeds;
- queue-side review;
- deployment only at an idle boundary;
- no experimental resume until the recovery revision is verified.

These conditions are in `docs/RECOVERY_CHECKPOINTS.md:159-185`.

## Underspecified items

- Exact integration locations in `acquire3.py` after branch drift.
- Exact manifest schema and serialization for the effective-pool digest.
- Exact cache keys and runtime fields used to reconstruct the effective pool.
- The numerical tolerance for GPU equivalence and “below 2%” timing measurement.
- The exact revision-B writer/policy implementation.
- The queue-side deployment and rollback commands.
- The exact ledger IDs and stage-gate entry for `trainer-rev8a`.
- The STIT receipt API and whether its current checkout is installed on either worker.
- The exact owner and review authorization needed to stage the branch.

The patch specification itself acknowledges these gaps (`TRAINER_PATCH_SPEC.md:171-178`).

# 5. CONTRADICTIONS AND STALE STATEMENTS

Historical documents are explicitly allowed to differ, but many active-looking sections are not marked clearly enough. Most damaging first:

1. **Worker checkout hashes**

   - `STATE.md:379-383` says both workers used `c6aee34`.
   - The newer live table says worker 1 is `3068d54` and worker 2 is `ef1cb71` (`STATE.md:78-83`; `docs/PINS.md:10-18`).

   The reconciliation explicitly says `c6aee34` was superseded (`reviews/20261213_astra_63_upb_review/RECONCILIATION.md:6-7,54-55`).

2. **Audit ledger revision**

   - `docs/dgx.md:31-35` says the installed ledger is revision 385.
   - `STATE.md:466-468` says checkout 419 and installed 397.
   - `AUDIT_LEDGER.md:4-13` is generated from yet another source revision, `ce731b2`.

   No single line establishes which ledger is authoritative on each worker.

3. **STIT installation**

   - `STATE.md:82` says STIT `fac6630` is installed on both workers.
   - `STATE.md:471-475` says worker 1 has `986d853`, worker 2 has `66eb14b`, and `fac6630` is only the next deployment.
   - `docs/PINS.md:14-18` later declares `fac6630` canonical.

4. **Budget ceiling**

   - Current policy is hard 180 and soft 140 (`STATE.md:136-156`; `PLAN.md:11`).
   - Older state says the budget ceiling is 140 (`STATE.md:476-478`).
   - `docs/NEXT_CYCLE.md:1-6,16-19` uses an 80-hour historical budget.

   The historical annotation is not consistently carried into operational sections.

5. **Release candidate status**

   - `docs/RELEASE_REGISTRY.md:12-15` calls v0.2.0 a complete staged candidate awaiting publication.
   - `docs/MODEL_CAPABILITY.md:102-112` says it is not yet a release candidate.
   - `FINDINGS.md:164-170` says nothing is a release candidate.

6. **Weights licence and clean-environment status**

   - `releases/v0.2.0-preview.1/DECISION.md:32,51-59` says the weights licence and fresh-environment check are open.
   - The same document says the licence was decided and matched-environment checks completed (`:85-106`).
   - `STATE.md:161-168` likewise treats the licence as decided.

7. **Trailing non-speech duration**

   - `docs/MODEL_CAPABILITY.md:45-52` says approximately 1.3 seconds.
   - `STATE.md:281-285` and `releases/v0.2.0-preview.1/DECISION.md:20-30` say 1.59 seconds and describe 1.3 as superseded.

8. **Keeper status and timestamps**

   - `STATE.md:3` is timestamped 12:20 and says both workers are queued.
   - `STATE.md:5-15` records later restarts and running work.
   - `STATE.md:74-91` presents a table written at 13:40/15:21.
   - `STATE.md:130-131` still describes a keeper dry run before activation.

   The file does not clearly separate superseded operational snapshots from current state.

9. **Queue/readout progress**

   - `STATE.md:124-131` says no reviewed work followed the earlier queues.
   - `STATE.md:199-205` later lists active chains and C1b tables.
   - `STATE.md:205` says tables exist but must not be opened until the marker and audits are complete.

10. **F2 review state**

    - `STATE.md:181` says the F2 read-only review is running.
    - `reviews/20261213_night/RECONCILIATION.md:34-42` records the review as completed with fixes.

11. **Rev7 branch head**

    - `STATE.md:296-302` names `475543f` as the reviewed local head.
    - `STATE.md:410-414` names `bc35d41`.
    - `docs/PINS.md:18` later names `475543f`.

12. **Worker login state**

    - `docs/STANDALONE.md:66-70` says worker 2 is logged in and worker 1 is not.
    - `docs/coordinator.md:53-69` also says worker 2 is logged in.
    - `docs/coordinator.md:87-89` says worker 2 is not logged in.

13. **Execution location**

    - `docs/dgx.md:7-11` says the repository is not executed in place by workers.
    - `docs/STANDALONE.md:5-26` says new work is launched from `~/upb` on workers.

    These may describe different campaign generations, but the boundary is not explicit enough for a new coordinator.

14. **GPU verification**

    - `FINDINGS.md:185-200` says GPU-dependent code remains unverified.
    - `docs/STANDALONE.md:42-61` and later state sections describe worker validation as completed.

15. **Rev6 review status**

    - `docs/REVIEW_STATUS.md:8-12` calls rev6 authoritative while saying no GPU arm was read.
    - `STATE.md:177-181` records GPU readouts and validation activity.

16. **Release publication prerequisites**

    - `docs/RELEASE_PROCESS.md:14-21` says the candidate still waits for the weights licence.
    - `releases/v0.2.0-preview.1/DECISION.md:101-106` says that decision was already made.

# 6. DECISIONS THAT ARE NOT YOURS

- Whether to upload or publish the staged v0.2.0 files (`STATE.md:497-500`; `docs/RELEASE_POLICY.md:62-70`).
- Whether the owner has listened to and approved the exact 39-file candidate (`STATE.md:161-168`; `releases/v0.2.0-preview.1/DECISION.md:101-106`).
- Confirmation of the exact weights licence, because the documents say both OPEN and decided (`releases/v0.2.0-preview.1/DECISION.md:32,101-106`).
- Whether to reserve budget above the 140-hour soft cap (`STATE.md:136-156`; `PLAN.md:113-114`).
- Any change to the hard budget ceiling (`STATE.md:497-500`).
- Promotion to G2 or any new model release (`PLAN.md:95-102`; `STATE.md:497-500`).
- Deleting or retiring checkpoints, runs, queues, or historical material (`STATE.md:497-500`; `AGENTS.md:69-84`).
- Stopping legacy keepers or removing old cron entries (`STATE.md:66-70`).
- Pushing/installing the local STIT commits or changing another repository (`STATE.md:211-214`; `AGENTS.md:69-70`).
- Choosing a new worker allocation when both tracks compete for one GPU per machine (`AGENTS.md:20-22`; `docs/RELEASE_PROCESS.md:92-95`).
- Treating the amended C1 gate as the publication or promotion gate rather than a separately labelled research verdict (`docs/NEXT_CYCLE.md:345-370`).

# 7. RISKS IN THE FIRST 24 HOURS

| Risk | Detection | Recovery status |
|---|---|---|
| Queues drain while the coordinator assumes work is running | `qstat.py`, keeper log, queue age, GPU state (`STATE.md:74-77`) | The repository gives `start_worker.sh` and expiry rules (`STATE.md:241-248`; `AGENTS.md:108-116`). The exact live/watch activation command is missing. |
| Worker reboots again | `date -u`, boot history, keeper log, memory sampler (`STATE.md:43-49,74-77`) | `qlive.py`, `qrecover.py`, heartbeat handling, and latch moves are documented (`docs/STANDALONE.md:183-188`). The root cause of the last reboot is unknown. |
| Full disk blocks checkpoints or readouts | Storage guard and `df`; current recorded free space was 833 GB / 968 GB (`STATE.md:88-89`) | A guard exists (`docs/storage.md:33-38`), but the exact reserve argument and cleanup procedure are not registered. Recovery checkpoint disk protection is not implemented (`docs/RECOVERY_CHECKPOINTS.md:64-89`). |
| Keeper attention/stop latch prevents automatic restart | `KEEPER_ATTENTION`, `KEEPER_STOP`, keeper log (`docs/STANDALONE.md:162-182`) | Latch recovery is documented, but live activation and rollback are not. |
| Budget refusal blocks a queue entry | `standalone/budget.py`, committed-hours calculation, ledger gate (`STATE.md:136-156`; `docs/STANDALONE.md:77-101`) | Correct response is to refuse or obtain owner-approved scientific reserve. The repository gives no safe override, which is correct. |
| Stale worker code or STIT pin produces non-authoritative results | Compare worker hashes to `docs/PINS.md`, inspect installed ledger and STIT | Detection is possible, but the repository lacks one authoritative deployment inventory and a rollback command. |
| A marker exists for incomplete or stale readout data | Audit entries and pairs before opening tables (`reviews/20261213_audit/AUDIT.md:3-14`) | Audit catches some failures. The review records an unresolved stale-file/expected-process-substitution risk (`reviews/20261213_muse_fixes_review/MUSE_FIXES_REVIEW.md:59-75`). |
| Checkpoint loss forces an untracked restart | Checkpoint siblings, hashes, EMA/RNG presence, queue logs | The last loss restarted from scratch, and rolling recovery is still not implemented (`STATE.md:29-41`; `docs/RECOVERY_CHECKPOINTS.md:1-11`). |
| Owner approval remains unavailable and GPUs idle | Release decision and queue state | This is an intentional blocker; it must be written explicitly in `STATE.md`, not silently bypassed. |
| A readout is scientifically misclassified | Apply registered and amended gates separately; preserve failed verdicts | The rules exist, but the exact C1 recording workflow and verdict file schema do not. |

# 8. TOP TEN DOCUMENTATION FIXES

1. **Create one canonical live-state file.** Move superseded operational snapshots out of `STATE.md`, retain only one timestamped worker/queue/pin table, and label every historical block (`STATE.md:3-15,74-91,346-430`; `docs/PINS.md:1-6`).

2. **Publish one deployment inventory.** Record worker checkout, STIT, evaluator, encoder, trainer, ledger revision, and deployment time in one generated table; reconcile `STATE.md`, `docs/PINS.md`, `docs/dgx.md`, and `AUDIT_LEDGER.md`.

3. **Unify release status.** Replace the conflicting candidate/licence/clean-environment statements with one status matrix covering staged, listened, licensed, reviewed, owner-approved, and uploaded (`docs/RELEASE_REGISTRY.md:12-15`; `docs/MODEL_CAPABILITY.md:102-112`; `releases/v0.2.0-preview.1/DECISION.md:32-106`).

4. **Add an exact worker preflight runbook.** Include SSH assumptions, both aliases, date, queue, keeper, GPU, disk, budget, expected outputs, and where the captured results are stored (`STATE.md:74-77`; `docs/dgx.md:3-5`).

5. **Document keeper activation and rollback exactly.** Replace the placeholder cron path and describe live/watch switching, expiry handling, latch clearing, rollback, and success markers (`docs/STANDALONE.md:162-191`; `STATE.md:241-248`).

6. **Make C1 readout reproducible.** Register the marker path, entry prefix, `SINCE_UTC_ISO`, audit output paths, table filenames, parent rows, registered gate, amended gate, and verdict destination (`docs/NEXT_CYCLE.md:288-374`; `experiments/nc1/audit_entries.py:6`; `reviews/20261213_audit/AUDIT.md:3-14`).

7. **Split the checklist into executable rows.** Each row should have owner, machine, exact command, prerequisite, expected output, failure action, and evidence path; remove bundled `[~]` items (`STATE.md:158-219`).

8. **Complete the trainer revision contract.** Specify the exact `acquire3.py` integration points, digest schema, checkpoint index format, recovery writer, test thresholds, GPU equivalence margin, deployment command, and rollback (`TRAINER_PATCH_SPEC.md:17-178`; `docs/RECOVERY_CHECKPOINTS.md:159-185`).

9. **Make STIT provenance operational.** Record the installed pin, local commits, receipt schema, roster/identity fixtures, missingness policy, and owner-approved push/install action (`STATE.md:211-214`; `docs/PINS.md:14-18`).

10. **Make evidence and report provenance auditable.** Every finding should name source commit, ledger revision, artifact hashes, superseded values, and the exact row updated in `STATE.md`, `PLAN.md`, `FINDINGS.md`, and the relevant report (`AGENTS.md:31-36,99-101`; `reviews/20261213_audit/AUDIT.md:23-45`).

Nothing in this handover verifies live worker state, queues, keeper health, disk, budget, C1b marker presence, trainer tests, branch integration, owner approval, or release publication.