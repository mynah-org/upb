# Rolling recovery checkpoints for the acquisition trainer — ANALYSIS AND PROPOSAL (13 December 2026; NOT implemented)

**Reviewed on 13 December by two independent reviewers with different verdicts — scientific: DEFER; implementation:
GO WITH CHANGES — see `reviews/20261213_recovery/RECONCILIATION.md` (what both require, the merged changes, the
recommendation). The owner decided on 13 December: section 8 (policy, version 2) is the design to implement; sections 4-6 are the
reviewed version 1 and are superseded where they differ (cadence, reuse of scientific checkpoints, order of work).**

Status: analysis written after the unexplained restart of worker 1 on 13 December (a training lost at step 500 of
4,000 with no checkpoint; `STATE.md`, incident). **Nothing here is implemented. The active trainer (revision 6, stage
gate `R6P`) is not touched; the change goes through an independent review, then one reviewed trainer revision
together with the resume invariants of `reviews/20261213_astra_63_upb_review/TRAINER_PATCH_SPEC.md`.**

## 1. Goal and constraints (owner, 13 December)
- Lose at most about 5 minutes of training to an abrupt stop (power cut, reboot, kill).
- Overhead under 2 % of training time if feasible; disk use small and predictable (both workers have run out of
  disk before).
- At most TWO valid recovery checkpoints per active training, plus the temporary space of an atomic write.
- Only the state a deterministic resume needs; no duplication of anything frozen.
- Scientific checkpoints (the `--save-every` steps, their index files and hashes) stay separate and unchanged.
- The resume is verified by a simulated abrupt interruption. A disk-space guard; cleanup after the job has completed
  and been validated.

## 2. Measurements (MEASURED on worker 2, CPU only, on a real checkpoint of 13 December: `A0B0`, step 2,000)
| what | value |
|---|---|
| full checkpoint file | 5.02 GB (5,021,277,989 bytes) |
| inside it | trained weights (`model`: backbone and flow head) 1.26 GB; averaged weights (`ema`: backbone 1.25 GB + encoder 3.4 MB); optimizer state 2.50 GB (two moments per parameter); encoder 3.4 MB; random-generator states (Python, CPU, GPU, flow) about 10 kB; sampler order and position, completed passes, clipping statistics, configuration, parent record: negligible |
| write of the whole file with `fsync`, then atomic rename | 2.6 s |
| SHA-256 of the written file | 2.6 s |
| the same with every tensor as 16-bit floats (NOT a valid resume state: shown for size only) | 3.76 GB, 1.8 s |
| training speed | Kabyle arms 0.59 s per step (2,000 steps in 1,185 s); French arms about 1.2 s per step (4,000 steps in about 80 min) |
| free disk | 833 GB (worker 1), 925 GB (worker 2) |
Not measured: the cost INSIDE the training process (copying the state from the GPU to host memory first; expected
1-2 s for 5 GB on unified memory) and its effect on step time around the write — step 1 of the implementation plan.
**Nothing in the checkpoint is frozen**: in the scope used by every arm (`joint`) the whole backbone is trained, so
weights, averaged weights and optimizer moments all change at every step. The codec and the tokenizer are frozen
and are ALREADY not in the checkpoint. There is no duplicated frozen part to remove.

## 3. What a deterministic resume needs (all of it is in today's checkpoint schema)
Weights; averaged weights and the EMA step count (its decay depends on the step); optimizer moments and step;
the learning-rate schedule (a function of the step and of the recorded options: no separate state; the warm-up is
part of it); the four random generators (Python, host, GPU, the flow-noise generator); the sampler's order and
position for EVERY pool (donor, replay, any contrast draw) and the completed-pass counters; gradient-clipping
statistics; the step. The existing resume path restores these and was shown bit-exact on the CPU (ledger entry
NA-D07); on the GPU a resumed run is NOT bitwise equal to an uninterrupted one — neither is a same-seed rerun
(encoders 2 % apart at step 2,000, section 14 of `docs/SUPERVISED_TRACK.md`). A recovery resume therefore gives "a
run of the same recipe that was interrupted", and must be RECORDED as such.
Missing today (the independent review's findings 03-04, the patch specification): the resume does not verify the
manifests', tokenizer's and effective pools' identity, a pre-existing step file is not validated, the newest
checkpoint is not checked against its index. **Rolling recovery makes resumes routine, so those invariants are a
PREREQUISITE of this feature, not an optional extra.**

## 4. Options
| option | loss at a crash | overhead (write 2.6 s + hash 2.6 s + an assumed 1.5 s copy = 6.7 s per recovery point) | disk per active training |
|---|---|---|---|
| A. every 250 steps | 2.5 min (Kabyle), 5 min (French) | 4.5 % (Kabyle: 6.7 s per 148 s); 2.2 % (French) | 2 × 5.02 + 5.02 temporary = 15.1 GB |
| B. every 500 steps | 4.9 min (Kabyle), 10 min (French) | 2.3 % (Kabyle); 1.1 % (French) | 15.1 GB |
| **C. every 5 minutes of wall time, at the next step boundary (PROPOSED)** | 5 min + one step, whatever the step time | 2.2 % with the hash in the training process; **1.4 % if the hash is computed by a detached helper after the rename** (the file is "pending" until its index exists) | 15.1 GB |
| D. C with recovery points WITHOUT the optimizer moments (2.5 GB instead of 5.0) | 5 min | about 0.8 % | 7.5 GB — **REJECTED**: the resumed optimizer would restart its moments; not the same recipe |
| E. C with 16-bit tensors | 5 min | about 1.1 % | 11.3 GB — **REJECTED**: not bit-exact, changes the run |
Target check for C: loss ≤ 5 min ✔; overhead < 2 % ✔ only with the detached hash (else 2.2 %); disk 15.1 GB per
training, one training per worker at a time: 15.1 GB per worker ✔.

## 5. Proposed design (C)
- **Separate files, separate directory**: `<run>/recovery/rec_<step>.pt` + `rec_<step>.json` (index: step, SHA-256,
  byte size, wall time, the schema, the manifest / tokenizer / effective-pool digests of the patch specification,
  the trainer's source hashes). Scientific checkpoints `checkpoint_<step>.pt` are written exactly as today, at the
  same steps, and are never created, replaced or deleted by the recovery code.
- **Atomic write**: write `rec_<step>.pt.tmp` → flush → `fsync` → rename → `fsync` of the directory; then the index
  the same way. A recovery point is VALID only if its index exists and the file's hash equals it. A `.tmp` or an
  unindexed file found at start is a leftover: ignored and removed by the cleanup, never resumed from.
- **Retention**: after a new point is VALID, delete older ones so that at most two valid points remain (the newest
  and its predecessor: if the newest turns out unreadable the resume falls back once, and says so).
- **Cadence**: `--recovery-every-s 300` (0 = off, the default until the revision is deployed); checked at each step
  boundary; never during a scientific save's step (the scientific checkpoint of that step is itself a valid
  resume point and is used as one).
- **Disk guard** before each recovery write: free space on the run's filesystem ≥ 3 × the last checkpoint size +
  the configured reserve (`UPB_MIN_FREE_GB`); if not, skip the recovery point, log it, continue training (a
  recovery point is a convenience; a scientific save that cannot be written still fails the run, as today).
- **Resume**: only through the launcher, only when the queue entry is re-dispatched after `qrecover.py` marked the
  interruption; it picks the newest VALID point (recovery or scientific), verifies the invariants of the patch
  specification BEFORE any write, restores every item of section 3, truncates logs to that step keeping the
  removed tail beside them, and records in `results.json`: `interruptions` (wall time, last logged step, resumed
  from which file and hash, steps redone). A training that cannot verify refuses and stays for a person.
- **Cleanup**: when the run ends COMPLETE and its final scientific checkpoint equals its index, the launcher removes
  `recovery/` and records the bytes freed. A FAILED or interrupted run keeps its recovery points (bounded: two).
- **What resumed runs mean scientifically** (to be confirmed by the scientific review): a resumed arm is flagged
  in its results and in the execution audit (`interruptions` non-empty); it is admissible to readouts as a run of
  the recipe; any block that requires an uninterrupted run says so in its pre-registration.

## 6. Implementation plan (after the reviews; one trainer revision with the resume invariants; stage review)
1. Instrument (no behaviour change): time the existing scientific saves inside the trainer (copy, write, hash) and
   log them — the missing in-process measurement — on the next deployed revision.
2. Resume invariants and checkpoint-chain checks (patch specification items 1-2), with their tests.
3. Recovery writer, retention, disk guard, cleanup; `--recovery-every-s`, default off.
4. Tests without a GPU: atomicity (a kill between write and rename leaves no valid point; between rename and index
   leaves an unindexed file that is ignored), retention never drops below one valid point, the guard skips and
   logs, cleanup removes only `recovery/`, scientific files are byte-identical with the feature on and off.
5. **Abrupt-interruption test on a worker (small real run)**: start a short training with recovery every 60 s,
   `kill -9` the trainer at a random moment (three times: before the first point, between points, during a
   write), re-dispatch, and require: completion; `interruptions` recorded; on CPU, final weights bit-equal to an
   uninterrupted run of the same seed; on GPU, the same gates as a same-seed rerun.
6. Measure the real overhead on one arm (same recipe with and without recovery points); accept only under 2 %.
7. Deploy with the stage gate; enable per block in the pre-registration.

## 7. Until it exists
Trainings stay uninterrupted-or-restarted (a lost training restarts from step 0, as `K0Xc` did). Cost of the
incident of 13 December: 10 minutes of training lost, 26 minutes of GPU idle. A memory sampler now writes one
synced line per minute on each worker (`~/upb-runtime/audit/mem_util.csv`), so that the minute before a crash is
on disk.

## 8. Owner's decision (13 December, after the two reviews) and policy, version 2 — DESIGN; still not implemented
**Decision.** A compromise between the two reviews: FIRST the resume invariants, the save-timing instrumentation and
their regression tests (no change to running trainings); rolling recovery is NOT postponed to the next generation
but follows an ADAPTIVE, configurable policy by the expected duration of the training. Reason beyond GPU time: both
workers have rebooted without warning before, no UPS can be installed for now, and an unattended interruption
costs operator time and idle hours, not only the minutes of training (13 December: 10 minutes of training lost,
but the worker waited for a person).

### 8.1 Cadence by expected duration (configurable; these are the defaults)
| expected duration of the training | extra recovery points | at today's step times |
|---|---|---|
| up to 30 minutes | none | Kabyle, 2,000 steps (20 min): none |
| 30 to 60 minutes | every 15 minutes | Kabyle, 4,000 steps (40 min): about every 1,500 steps — in practice covered by the scientific saves at 2,000 and 3,000 (8.2) |
| 60 to 120 minutes | every 10 minutes | French, 4,000 steps (80 min): about every 500 steps; cost about 1.1 % |
| over 120 minutes | every 5 minutes | a consolidated run: about 2.2 % with the hash in-process (to be measured) |
- **The cadence in minutes is converted ONCE, before the run, into a fixed interval in STEPS** (the scientific
  review's requirement: every arm of a block then has the same recovery steps, and nothing depends on wall time
  during the run): `interval_steps = floor(cadence_seconds / seconds_per_step / 50) × 50`, with `seconds_per_step`
  declared in the block's specification from a measured run of the same recipe (or its smoke), never estimated
  inside the run. The specification and `config.json` record the expected minutes, the tier, the interval and
  where the step time came from.
- Options: `--recovery-policy adaptive|off|steps:N` (default `off` until the revision is deployed and a block's
  pre-registration turns it on), `--expected-minutes M`, `--recovery-keep 2`.
### 8.2 Scientific checkpoints as recovery points (no duplicate writes)
A scientific checkpoint holds the complete state (section 2-3): it IS a valid recovery point. Therefore: no
recovery point is written at a step that has a scientific save, nor at a recovery step that falls within a FIFTH of an
interval before the next scientific save (so that the longest stretch without a valid point is at most 1.2 times
the cadence: with half an interval, a 40-minute run saving at 2,000 steps would have had 20 minutes uncovered
under a 15-minute tier); the picker considers both kinds; retention ("at most two") counts and
deletes ONLY `recovery/rec_*` files — a scientific file is never deleted, moved or rewritten by this code, and its
bytes and index are identical with the feature on or off (a test).
### 8.3 Invariants that hold in every case
- **No resume from an incomplete state**: a point is usable only if its index exists, the file's hash equals it,
  its state is finite, it carries every item of section 3 (EMA and all four random generators PRESENT — their
  absence refuses, it does not fall back to fresh values), and the run's inputs equal the recorded ones (manifests
  by role, tokenizer, ordered effective pools, options, parent, trainer sources).
- **No opportunistic selection**: the point is chosen by code — the newest valid one by step, of either kind —
  never by a person and never by a metric; at most two automatic resumes per run, the third stop needs a person;
  a run that ended FAILED or STOPPED by a gate is never resumed (its `recovery/` is quarantined, not used); every
  resume is recorded (`interruptions`) and the arm is flagged in its results and in the execution audit; a block
  may require uninterrupted runs in its pre-registration.
- Two valid recovery points at most; atomic write (temporary file, fsync, rename, directory fsync, then the
  index, then retention); disk guard before and DURING the write (a failed write removes its temporary file, is
  logged and counted in the results, and training continues; a failed scientific save still fails the run);
  cleanup of `recovery/` only after the run is COMPLETE and its final scientific checkpoint was re-verified.
- The environment's fingerprint (machine, driver, CUDA, PyTorch) is recorded in each point and compared at resume:
  a difference refuses the automatic resume.
### 8.4 Unattended interruptions (the operational half)
Today, after a reboot, the keeper reports `attention` and waits for a person to run `qrecover.py`, move the
heartbeat aside and (for a training) move the partial output aside. To make an interruption cost only the minutes
since the last point, the design adds — as SEPARATE, separately reviewed changes, after the trainer revision:
(a) a `qrecover.py` branch for this trainer (it has none: the implementation review's point 2): dead-worker
evidence → the entry goes back to PENDING with ONE `--resume` on the newest valid point, the output is not moved
aside; a result file present → left for a person; (b) the keeper may do that recovery itself ONLY when the
machine's boot time is later than the last heartbeat (a process cannot have survived a reboot — the one case in
which "the job is dead" needs no person); every other attention case stays manual.
### 8.5 Order of work and acceptance (nothing is deployed before the last step)
1. Trainer revision A (no behaviour change for fresh runs): resume invariants, checkpoint-chain checks, empty-pool
   and non-finite refusals (patch specification items 1-5), in-process timers around the existing saves (copy to
   host, write, fsync, hash, peak host memory); regression tests; independent review; stage gate.
2. **Measure end to end** on a worker with revision A: the real cost of a save inside training, and an A / B of
   one recipe (same seed) with extra saves at the planned interval against without — overhead accepted only under
   2 % for the tier concerned.
3. Trainer revision B: the recovery writer, the policy of 8.1-8.3, cleanup; tests (the implementation review's
   fourteen, plus: scientific files byte-identical on / off; the conversion of 8.1; no point within a fifth of an
   interval before a scientific save).
4. **Parity of the resume**: CPU — final weights, EMA, optimizer, sampler and generators tensor-equal to an
   uninterrupted run after a kill at three points (before the first point, between points, during a write);
   GPU — a deterministic single-step check after restore, and at least six seeds of a short recipe, resumed
   against uninterrupted, compared on the block's own outcome measures with a pre-stated equivalence margin.
5. The queue-side changes of 8.4, reviewed on their own.
6. Deployment at an idle boundary with the stage gate; turned on per block in its pre-registration.
The scientific plan and the budget are unchanged by any of this: no queued entry is modified, and the validation
runs of steps 2 and 4 are small, pre-registered as engineering validation and counted in the budget like any job.

## 9. Atomicity under interruption: the invariant, the fault-injection matrix, and what "identical" means (owner, 13 December 2026; binding on trainer revision A and on the recovery writer)
**The invariant.** An interruption at ANY instant of a save never makes the last previously valid checkpoint
unusable: after the interruption, a resume from that earlier checkpoint is accepted without manual repair, and
nothing that the interrupted save left behind is ever taken for a valid state. A save is valid only when its
checkpoint file, its index entry and its recorded hash all exist and agree.
**Fault-injection matrix (to implement as tests; one test per row, each run for a scientific checkpoint and — once
the writer exists — for a recovery checkpoint).** Interrupt (raise from an injected hook, and for rows marked K also
by killing a child process) at each boundary, then assert the three post-conditions below.
| # | interruption point | K |
|---|---|---|
| F1 | before anything is written | |
| F2 | during the write of the temporary checkpoint file (partial bytes) | K |
| F3 | after the write, before the file's fsync | K |
| F4 | after fsync, before hashing | |
| F5 | during hashing | K |
| F6 | after hashing, before the temporary index is written | |
| F7 | during / after the temporary index write, before its fsync | K |
| F8 | after both temporaries are durable, before the checkpoint is published (rename) | K |
| F9 | between the two publications (checkpoint renamed, index not yet) | K |
| F10 | after both publications, before the directory fsync | K |
| F11 | after publication, before the save telemetry / results are written | |
| F12 | during cleanup of an older recovery checkpoint (before, during and after the removal, and before the retention record is updated) | K |
| F13 | a disk-full error at each write above | |
**Post-conditions, asserted after every row.** (P1) the previous valid checkpoint is still accepted by the resume
checks, unchanged in bytes; (P2) whatever the interrupted save left (temporary files, a published checkpoint
without index, an index without checkpoint) is either absent or REFUSED as a resume source, and does NOT cause the
resume from the previous checkpoint to be refused — leftovers of an incomplete save are recognised as such
(by name or by the missing counterpart) and are quarantined or ignored by rule, never counted as "a later
checkpoint"; (P3) a save repeated after the interruption succeeds and yields a valid checkpoint. For F12 also:
never fewer valid recovery points after the interruption than the policy guarantees (the older one is removed
only after the newer is valid and durable).
**Design consequence to verify, not assume**: the order is write temporary checkpoint → fsync → hash the temporary
→ write and fsync the temporary index → publish checkpoint → publish index → fsync the directory; the "later
checkpoint exists" refusal must not fire on an unindexed leftover of an interrupted save (row F9 is today's
deadlock, found by the code review).
**Two different identities, never conflated.**
- *Numerical identity* (REQUIRED for a run that does not resume and uses no new option, and for a resumed run
  against an uninterrupted one): the same random-number consumption, batch order, loss values, tensor VALUES of
  model, encoder, EMA and optimiser state at every saved step — compared tensor by tensor after loading, with
  dtype and shape, exact equality.
- *Binary identity of the serialised file* (NOT a requirement): the bytes and the sha256 of a checkpoint file may
  differ between trainer revisions (storage device recorded in the file, container type, added provenance
  fields). The serialisation is not to be changed, kept or contorted merely to make hashes equal. Where an
  equivalence between revisions is claimed, it is shown by the tensor-by-tensor comparison and recorded as such;
  a file hash identifies one file, it is not an equivalence test.
- Consequence for the save path: choose the serialisation that is right for memory and safety (one host copy, no
  double copy); state in the revision's record which fields of a checkpoint changed and that file hashes are not
  comparable across the revision boundary.
**No deployment** of the branch before: the fixes, a new independent review, the fault-injection tests green, and
runtime validation on a worker (torch tests, resume smoke, numerical identity against the deployed trainer on a
short recipe, save-cost measurement).
