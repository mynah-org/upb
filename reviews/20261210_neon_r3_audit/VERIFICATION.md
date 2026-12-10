# Verification of the revision-3 implementation audit (2026-12-10)

Two read-only reviews by the external model on scrubbed bundles: a quick code review (`NEON_QUICK_CODE_REVIEW.md`,
33 findings F01-F33, prompt `PROMPT_QUICK.md`) and the adversarial implementation audit requested by the owner
(`NEON_R3_IMPLEMENTATION_AUDIT.md`, 13 items, defects D-01..D-13, prompt `PROMPT_AUDIT.md`). Every finding was
checked here against the code, the checkpoints or the queues before anything was changed. The bridge arms (R10)
were put on HELD (reason AUDIT) at 11:57 UTC and stay there until the gates at the end of this file pass.

Audit verdict: **not fit to run the bridge now**. Accepted. No finding says the forward / backward mathematics of
the corrected objective is wrong; the blocking items were the smoke check (it could pass with a broken resume or an
inactive corrected path), fail-open queue pieces, restart behaviour, and one undeclared difference from the
historical recipe (the units of the twin margin).

Class: T = trainer, C = test harness / check, Q = queue / operations, R = readout tool.

| Finding | Class | My verification | Action |
|---|---|---|---|
| D-01 / F03: generator state compared through `str()` (truncated), empty CUDA list passes | C | CONFIRMED (the stored state is a 5,056-byte tensor printed with an ellipsis; reproduced in `test_smoke_check.py`) | check rewritten as `v3/smoke_check.py` v2: `torch.equal`, non-empty CUDA states, sampler by JSON |
| D-02 / audit item 11: `resume_close` (< 1e-4) accepts a lost EMA, lost Adam moments, a wrong lr step | C | CONFIRMED by the arithmetic (3 steps at lr 1e-5 / 2e-4 cannot move a tensor by 1e-4). I had added that branch at 11:47 by transcribing the revision-2 acceptance; it was a weakening and it is **withdrawn**. The 11:46 / 11:48 passes did not depend on it (they met the 3x-rerun branch), but they were judged by a check with the D-01 hole: they are **not counted** as the preflight | branch removed; resume now needs equal states and optimiser structure, differences within 3x the spread of three straight runs AND below 5 % of one lr step, every logged term within 3x the rerun spread (floor 1e-6) |
| D-03: smoke passes with a corrected path inactive; bridge paths never run | C | CONFIRMED by reading the old check | v2 checks the fixed-weight identity flow = 0.75 flow_diag (+ flow_distill) on every logged step, anchor 0 then positive, margin on a strict subset of frames with voice dropout seen, gradient in exactly the trainable groups and non-zero, and adds two runs on the bridge arms' own paths (joint scope with margin; joint scope without donor rows). 17 mutation tests: each silent failure turns the verdict to FAILED |
| Audit item 10: resume discrepancy not decidable from the evidence | C | AGREED. Data per attempt in the audit table: rerun spread 6e-8..6.6e-7, resume 6e-8..1.1e-6; consistent with GPU arithmetic, not proof | decided separately on the CPU: `v3/run_acq3_cpu_resume.sh` (straight, stopped + resumed, straight rerun; bit-identical model, encoder, EMA, optimiser, generators, sampler, logs, provenance required; a non-reproducible rerun makes it INCONCLUSIVE, not a pass). Running on both workers |
| D-10a: twin margin on bare flow_diag, revision 2 on 0.75 x exp(logvar) x flow_diag | T | CONFIRMED (`acquire.py` `row_flow_loss` calls the full objective; factor 0.80-0.81 in revision 2). An undeclared difference for the bridge | margin now on `p_equal` x flow_diag: the units of the main loss at the fixed weight, i.e. revision 2 at log-variance 0. `twin_gap_diag` logs the bare gap. Still different from revision 2 by design: no distillation term in the margin, shared draws, voice dropout; the private skip generator advances once per step instead of twice |
| D-10b / F20: backbone draws not shared between true and twin, nor with the anchor teacher | T | CONFIRMED as latent (the present backbone has no stochastic layer: anchor is exactly 0 at step 1 with history noise on) | generator restored before the twin's backbone and flow head and before the teacher's backbone; test with a dropout layer in the toy backbone (fails on the old code) |
| D-10c: twin lengths taken from the true pack | T | CONFIRMED, harmless in `main` (segment-count assert) | explicit error in `contrast_terms3` |
| D-07: restart after a power cut without `--resume` appends to the logs and keeps the dead run's checkpoints | T + Q | CONFIRMED by reading (`save` returns if the file exists; only `results.json` was checked) | trainer refuses a fresh start in a non-empty directory; launcher continues a dead run from its last complete checkpoint (the trainer validates parent and options), moves a checkpoint-less partial run aside, never touches a finished one; log lines beyond the checkpoint are set aside on resume |
| D-08 / F16: resume overwrites the parent provenance, no validation of parent / options, crash at `step == last_step`, stdout says COMPLETE for a stopped run | T | CONFIRMED (the smoke's own `config.json` of run B showed `mode: resume, step: None`) | provenance kept, `resumes` list added, parent hash / weights and 40 experiment-defining options must equal the stored ones, guards added |
| D-09 / F12: a parent that already has the donor language is refused (blocks the consolidation stage); anchor silently off with donor share 1 | T | CONFIRMED | `--allow-existing-language`; anchor without replay rows is an error |
| D-04: `wait_files.sh` accepts any non-empty file | Q | CONFIRMED (reproduced: exit 0 on a SCORING_FAILED result) | passes only on a passing status, exit 8 on a failed one, missing on unreadable JSON, exit 2 without files |
| D-05 / F10: dependents of a FAILED entry stay PENDING; the serial gate released them and stalled the machine | Q | CONFIRMED (happened on worker 2, 11:27-11:46) | gate fixed earlier today (3 tests). `queue_worker.py` itself is left unchanged: it is the shared coordinator and jobs are running under it; the behaviour is recorded as a known limit |
| D-11 / F11: `qretry` releases HELD entries and keeps the gate marker; the one-off rewire helper has three defects | Q | CONFIRMED by reading. The rewire helper ran once and exited on PASS without writing | `qretry` refuses HELD and returns a gated entry behind its gate. The helper is kept as a record and must not be reused |
| D-06 / F04 / F07 / F15 / F29: `train3.py` | T | CONFIRMED by reading (`train.py` replaces the whole EMA shadow on `--init-from`) | no stage of the corrected campaign uses it: it now refuses to run until fixed, tested through `train.main` and smoked |
| D-12 / F27: two vacuous tests | C | CONFIRMED | rewritten: drifted stored weight + backward; history noise compared in train mode with identical draws, targets captured and compared with the clean latents |
| D-13: `bos_before_voice` outside the `bos` module, `eval_terms` eos weight hard-coded, clip statistics not checkpointed, non-atomic JSON, `--resume=PATH` | T | CONFIRMED | all corrected |
| F26: fixed-weight module converts direct children only | T | CONFIRMED as latent (the real network has that shape) | any depth and the module's own tensors; test |
| F33: per-row voice dropout draws when the scalar would not | T | CONFIRMED | draws only when a probability is non-zero |
| F19: output-directory check by string prefix | T | CONFIRMED | path containment |
| F13: `cp -n` under `set -e` | Q | NOT A DEFECT on these machines (returns 0, prints a warning; the smoke's resume run passed through it) | replaced anyway |
| F08: dev evaluation does not seed the skip generator; `None` averaged as 0 | T | **REJECTED**: in eval mode the objective never draws from that generator and always computes the distillation term (`samplers.py` lines 140-146) | the `or 0.0` removed so a `None` would now raise |
| F01: reuse table reads the earlier token schema only | R | CONFIRMED as latent: the reuse pipeline still writes the earlier schema, so no table was wrong | both schemas, unknown schema is an error; tables regenerated: identical in the standard mode |
| F02 / F06 / F17 / F24 (reuse table), F05 / F18 / F25 (split table), F09, F14, F28, F31, F32 | R | CONFIRMED | corrected (commit 3435b28); with caps excluded the paired intervals move by 0.01-0.05, no conclusion changes |
| Audit item 13: bridge command lines | — | CHECKED against the stored configurations: `R10-FLAT-A4K` equals historical A4K in parent (EMA), data caps, seed, steps, batch, multiplier 4, margin, pairs; `R10-FLAT-A0` equals historical A0K (`--donor-share 0 --batch-size 4`, joint, EMA, multiplier 4). Differences are the declared ones (fixed weight; for A4K also the corrected margin) | an EMA readout is added for the control when the arms are re-queued |
| Audit items 1, 2, 8 (loss weight in `acquire3`, parent loading cannot re-enable it, history noise) | T | audit verdict CORRECT; consistent with the smoke telemetry (flow = 0.75 flow_diag to 6 digits) | none |

Not verifiable from the bundle (audit): the evaluator's handling of the loss-weight keys. Checked here: inference
never reads them (`weights_loading.py` drops them; decoding does not use the loss).

## What must pass before the bridge is released

1. Unit tests on the worker CPU: 44 pass (objective, trainer helpers, smoke verdict mutations).
2. CPU resume experiment `RESUME_BIT_EXACT_ON_CPU` on both parents.
3. Smoke with check v2 COMPLETE on both parents (`R9e-ACQ3-SMOKE2-*`, and `R9d-ACQ3-SMOKE-FLAT1`).
4. The pending controls the bridge depends on, read with recall and twin false alarm.

All earlier verdicts stay in the queue entries' histories; failed run directories are under `runs/_moved_aside/`.

## 12:40 UTC — first runs of the corrected trainer: one more trainer defect, fixed

`R9e-ACQ3-SMOKE2-FLAT` FAILED at 12:28 (kept) and both CPU resume experiments stopped at their resume step: the new
resume validation compared the stored configuration, which holds the *parsed* twin pairs, with the command-line
string, and refused every resume. Class: trainer defect introduced by the correction of D-08; caught by the
preflight, before any experiment. Fix: the checkpoint stores the locked options exactly as given
(`config.options`) and the validation compares those; a checkpoint without the record is refused. Regression test
added (45 tests pass on the worker CPU). Failed attempts moved aside; smoke retried behind the serial gate (1 of
2), CPU experiments restarted on both workers.

## 13:10 UTC — second independent review (`LUNA_SECOND_REVIEW.md`, prompt `PROMPT_LUNA.md`) and gates so far

Read-only review of the corrected code by a second external model, asked to judge the fixes and the new code
without deferring to the first reviewer or to me. Its verdict: **not releasable yet**. Each point checked here.

Gates that had passed before its report, on the code of commit 8237090 (kept as evidence, superseded below):
CPU resume experiment `RESUME_BIT_EXACT_ON_CPU` on both parents (straight rerun bit-identical at steps 3 and 6;
stopped + resumed bit-identical in model, encoder, EMA, optimiser, generators, sampler, every logged term,
evaluations, provenance) and smoke v2 COMPLETE on the flat parent (resume differences 3e-8 / 1.2e-7 against a
spread of 1e-6 among three straight runs; fixed-weight identity error 5e-8; both joint paths active). So the GPU
differences seen in the morning are run-to-run arithmetic, not a state that is not restored.

| Second-review point | My verification | Action |
|---|---|---|
| Smoke v2: an empty joint / replay-only log satisfies `all(...)` | CONFIRMED (harness). In practice those logs hold 2 records, but the check did not require it | every log must hold exactly its expected steps; an empty log fails the identity and the group checks; `resume_exact` also needs equal step-3 states and equal terms. 5 new mutation tests (22 in all) |
| Smoke term floor 1e-6 looser than the stated 1e-7 | CONFIRMED | 1e-7 |
| Resume from `checkpoint_000000.pt` is not equivalent to a straight run: the checkpoint was saved before the post-evaluation seeding | CONFIRMED by reading (trainer; inherited order). Matters for a power cut before the first later checkpoint, which the new launcher would resume from step 0 | step-0 checkpoint written after the seeding |
| A torn last line in a JSONL log crashes the restart | CONFIRMED (trainer; my `truncate_log` parsed every line) | a torn last line is set aside with the lines beyond the checkpoint; a malformed line elsewhere stops the run; test |
| CPU experiment does not compare the whole payload | CONFIRMED (harness) | compares step, encoder configuration, clip statistics, provenance, optimiser parameter mapping, the stored configuration except the run-naming fields, every logged field except the wall clock, and fails on any payload key it does not compare. Re-run on both parents. Its other request (single thread) is not adopted: the 12-thread rerun was bit-identical, which is the control the experiment needs |
| Writes atomic but not durable; `smoke.json` not atomic | CONFIRMED | fsync of file and directory for JSON and checkpoints; atomic smoke report |
| Dependents of a dependency that ended in any non-accepted status stay PENDING (`queue_worker.py`) | CONFIRMED, and the reviewer judges my decision not to change the worker "not justified" | the serial gate now treats every final non-accepted status as dead (test over five statuses), so no machine stalls behind one. The worker itself is still unchanged: it is the shared coordinator under which jobs are running, and the remaining effect is an entry that stays PENDING and visible, not a wrong result. **Open decision for the owner**: patch the worker at a quiet moment |
| The control arm has no EMA readout | CONFIRMED (already listed) | added when the arms are re-queued |
| Historical control command not in its bundle | checked on the worker: A0K = base options + `--donor-share 0 --batch-size 4` with revision-2 defaults (multiplier 4), EMA parent: equal to the bridge control | none |
| D-03 / F03 / F22 "partial" | agreed, fixed by the first row | — |
| D-07 "partial" | agreed, fixed by the torn-log row | — |
| D-11 / F11 "not fixed" (one-off rewire helper) | the helper is a record of a one-off action | it now refuses to run |
| F02 / F24: with capped recordings excluded, the content column and the unit weighting | CONFIRMED, **still open**: the reuse table's content PER under `--no-capped` includes capped items, and `d` is unit-weighted while edited / control are pair-weighted. Standard-mode tables are unaffected | recorded as an open readout limit; `--no-capped` content columns are not to be cited |
| F32: interpolation writes its compatibility report before validating alphas | CONFIRMED, harmless (no checkpoint is written) | left as is |
| F08, F13 rejections | the second reviewer agrees with both | — |

Agreement between the two reviewers and my reading: the loss-weight handling, the corrected contrast and anchor
mathematics and the history noise are correct in the acquisition trainer; neither found a defect in the forward /
backward computation after the margin-units fix.

Superseding gates on the final code (commit of this entry): CPU experiments `HYBRID2` / `FLAT2` with the full
comparison; smokes `R9e-ACQ3-SMOKE2-HYBRID` (worker 1), `R9f-ACQ3-SMOKE3-FLAT-W1` (worker 1, the machine and parent
of the bridge), `R9f-ACQ3-SMOKE3-FLAT` (worker 2). `R9d-ACQ3-SMOKE-FLAT1` ran across a deployment and is not counted.

## 13:20 UTC — corrections requested by the owner

**Wording on the resume (correction of the 13:10 entry and of my chat reports).** I wrote that the CPU result shows
the GPU differences "are run-to-run arithmetic, not a state that is not restored". That is more than the evidence
supports. What is established: (a) on the CPU the resumed run is bit-identical to the straight run, with a
bit-identical straight rerun as the control; (b) on the GPU the resume differences are of the same size as the
differences among straight runs, with equal generator states, sampler, optimiser step counts and logged terms within
the same spread. Together these are **consistent with CUDA nondeterminism**; they do **not conclusively exclude a
restoration defect that exists only on the GPU path** (for example a CUDA generator or device-side state that the CPU
run never exercises). The GPU smoke bounds how large such a defect could be (below the thresholds), it does not
prove its absence.

**Thresholds are not relaxed retrospectively.** Final-code smokes on worker 1 (check unchanged, both COMPLETE):

| parent | part | resume vs straight | spread of 3 straight runs | limit 3 x spread | absolute cap (5 % of an lr step) |
|---|---|---|---|---|---|
| hybrid | model | 3.9e-7 | 3.0e-7 | 9.0e-7 | 5.0e-7 |
| hybrid | encoder | 5.3e-6 | 2.3e-6 | 6.9e-6 | 1.0e-5 |
| hybrid | EMA | 3.0e-6 | 1.3e-6 | 3.9e-6 | 1.0e-5 |
| hybrid | optimiser moments | 4.6e-7 | 3.3e-7 | 9.9e-7 | — |
| hybrid | logged terms after resume | 3.4e-7 | 2.8e-7 | 8.3e-7 | — |
| flat | model | 6.0e-8 | 6.0e-7 | 1.8e-6 | 5.0e-7 |
| flat | encoder | 1.2e-7 | 7.6e-7 | 2.3e-6 | 1.0e-5 |
| flat | EMA | 1.2e-7 | 6.6e-7 | 2.0e-6 | 1.0e-5 |

Evidence that one threshold sits inside the measured variability: the backbone cap (5.0e-7) is below the spread
among identical straight runs observed today (up to 9.8e-7 in the earlier flat smoke, 6.0e-7 here), so a correct
resume can exceed it by chance; the hybrid smoke passed at 3.9e-7. The cap stays as it is for this preflight. If a
later smoke fails on it alone, the failure is recorded as a failure, and a replacement criterion would be proposed
and validated separately (several resumes from one checkpoint against several straight runs, the cap set from that
distribution) before being used: not adopted here.

**`queue_worker.py` (prepared and tested, NOT deployed).** Safeguards v2 in `scripts/queue_worker.py` (the deployed
file is unchanged, sha 2b77e86d…): before each admission the worker blocks PENDING entries behind a dependency in
a final non-accepted status, transitively, recording the blocking dependency, its run and a kind (retryable: no
verdict was reached; definitive: a verdict, a failed gate or preflight, including a check that exits non-zero and
reports a fail status; transitive); it re-opens such entries, and only such entries, when the dependency is no
longer in that status (authorised retry); HELD, RUNNING and final entries are never changed; the pass is a pure
function of the queue. Tests (`tests/test_queue_worker_dependencies.py`, 11): transitive chains, kinds, accepted
statuses and legacy default, holds, retry and re-block with history, other kinds of block untouched, idempotency
and restart, reboot recovery of an interrupted job, cycles and unknown ids, a 60-entry chain in the worst order,
and a real worker process on an isolated temporary queue (block, hold kept, corrected retry, completion, an idle
restart that rewrites nothing). Dry run on copies of the 11 live queues, read-only: deployment would block 20
historical wave-1 entries that have been sitting PENDING behind two failed smokes (lanes `dgx1r9t`, `dgx2r9t`) and
nothing else; no entry would be re-opened. Deployment waits for a window with no active job on the machine; the
serial gate protection stays until then. Also seen: lane `dgx2r9y` shows an entry RUNNING since 09:54 that is not
consuming the GPU; left untouched, to be looked at in the same window.

## 14:00 UTC — audit ledger, remaining validations, bridge released through the gate

From here on the list of findings and their statuses lives in `AUDIT_LEDGER.json` / `AUDIT_LEDGER.md` (source
`build_ledger.py`; rules in `AGENTS.md`, "Audit ledger and release gates"). This file stays the narrative.

- The bridge queued at 13:21 was stopped at 13:24 while still waiting on its file gates (entry
  `R10c-FLAT-A4K-TRAIN` FAILED rc 143 by a deliberate stop; no run directory existed; the other `R10c` entries
  HELD) so that the release would go through one reconciled ledger (ledger OWN-07).
- Ledger: 113 findings (two Neon reports, the second review including its "partial" verdicts and un-numbered
  remarks, the revision-2 defects revision 3 must correct, own discoveries; regressions of corrective patches as
  findings of their own).
- Validations added for patched findings that had only been read or unit-tested:
  - **power cut, real SIGKILL of the trainer on the CPU, same launcher command issued again** (`POWERCUT-HYBRID`):
    mid-run with a simulated torn telemetry line (continued from checkpoint 3; 2 later lines and the torn line set
    aside), after the step-0 checkpoint (continued from step 0), before any checkpoint (partial output moved
    aside, started again), finished run (refused, untouched). Each recovered run is bit-identical to the straight
    reference in the whole checkpoint payload, telemetry and progress.
  - **power cut after the last checkpoint, before results.json** (`POWERCUT-LAST`): the restart ran no step, wrote
    the missing final evaluation once and a COMPLETE results.json whose history equals the reference's.
  - **source mutations of the objective** (7, all detected by the tests on the deployed revision) and tests of
    `wait_files.sh`, `qretry.py`, `split_table.py`, the release tool and the gate itself.
- Gate on worker 1 at 13:58, stage `R10_RELEASE`: COMPLETE (ledger consistent; 40 blocking findings all VERIFIED
  or REJECTED; deployed sources equal to digest 3195989e…; every named evidence passing and produced by those
  sources; every named test in the passed lists). 25 deferred non-blocking findings are listed in the gate output
  with rationale and mitigation; 14 PATCHED and 6 OPEN findings do not block this stage and stay open in the
  ledger (they block `R10_READOUT`: 1, `C4`: 2, `C5`: 2, `LATER_ARMS`: 1, or no stage).
- Released with `qrelease.py` against that gate file: `R10d-FLAT-A4K-TRAIN` started 13:59 after its own preflight
  recomputed the gate (COMPLETE 13:59:17).

## 15:30 UTC — bridge complete; queue worker deployed on worker 1, with a side effect

- Bridge stage C0 complete and read through the readout gate (`ACQ_READOUT.md` 14:55 and 15:25): G3 PASS.
- **`queue_worker.py` safeguards v2 deployed on worker 1 at 15:20**, in a window with no running job on any of its
  five lanes (bridge finished 15:17): previous file and the five queue files backed up next to them, new file
  installed, the five lane workers stopped by exact PID and restarted by their own loops; every heartbeat reports
  `upb-queue-safeguards/2`. Lane `dgx1r9x` (the campaign lane) is unchanged. Worker 2 still runs safeguards/1.
- **Side effect, not predicted by my dry run (ledger OWN-20).** The dry run had listed the 10 entries the
  reconciliation would block. It did not simulate what becomes admissible afterwards: the historical entry
  `R9-W1-SELECT` accepts BLOCKED dependencies, became admissible as soon as its eight dependencies were blocked, and
  **ran** at 15:21:06. It is a CPU script; it found its output of yesterday, refused to overwrite it and exited 1
  after 2 seconds. Nothing was modified, no GPU job started. Its 16 dependents (historical wave-2 trainings and
  evaluations, superseded by the `R9b-W2-*` runs) were then blocked as retryable. Had the script passed, those
  historical 8K-step trainings would have started on worker 1: this was avoided by the script's own guard, not by
  my procedure. Result on lane `dgx1r9t`: 26 entries PENDING → BLOCKED, 1 PENDING → FAILED; the file before the
  deployment is kept as `campaign_20261209_dgx1r9t.json.before_worker_v2_20261210T1520`.
- Correction of the procedure: `experiments/r9/qdryrun.py` simulates reconciliation and admission to a fixed point
  for both outcomes of every started entry and lists `would_start` (test added). On worker 2 it lists 17 historical
  entries that would start; they must be put on HOLD before the worker is deployed there. Not done yet: worker 2
  has jobs behind its serial gate.

## 16:05 UTC — independent review of the queue infrastructure and the gate (`LUNA_OPS_REVIEW.md`)

Requested before touching worker 2 (owner: independent review for substantive changes to recovery infrastructure).
Verdict: **the worker-2 deployment plan was not safe as written**; it also found holes in my readout check, release
tool, comparators and in the gate's evidence model. All 23 points are in the ledger as `LO-*` (141 findings in all);
three findings I had marked VERIFIED were re-opened through them (NA-I12c, LU-05, OWN-20).

Corrected, tested and evidenced on the unchanged code revision (commit 6dd4977; sources digest unchanged):
- **Readout check** (LO-03, BLOCKER): the first version accepted a fabricated directory. Version 2 compares identities
  with a checked reference evaluation of the same panels (items of every panel exactly once, token inventory, host
  targets with numeric scores, recognised items with the reference's transcriptions, exactly the three scorers) and
  is never COMPLETE without a reference. The review's fabricated directory is a test case. The nine real
  directories read so far pass; the bridge readouts stand.
- **Comparators** (LO-12): recursive comparison of whole run payloads (both sides' keys at every level, every common
  checkpoint, results.json, logs), re-run on the existing runs: resume and rerun of both parents and the four
  power-cut recoveries are identical. The earlier verdicts stand, now on a complete comparison.
- **Release tool** (LO-08): releases only a hold that names that stage's gate, and a training entry only if its own
  preflight recomputes that gate.
- **Gate evidence** (LO-13): records must be dated and, when code-dependent, carry the final source digest;
  repository test evidence must carry the digest of the files it ran on, equal to the ledger's.

Not corrected yet, blocking the new stage `W2_DEPLOY` (11 findings): one-GPU invariant not enforced by the serial
gate (LO-01), a re-opened serial entry loses its gate (LO-02), admission accepts waiting dependencies listed in an
allow-list (LO-04), dry run incomplete (LO-05, LO-06), recovery of a stale RUNNING entry can duplicate a live child
(LO-07, lane y of worker 2), lock paths, legacy entries, allow-list defaults, fail-open power recovery (LO-16,
LO-17, LO-19, LO-20). Worker 2 stays on the previous worker with the serial gate until these are closed.
Rejected with reason: re-classifying the GPU-only resume residual as blocking (LO-L1: the owner fixed its wording
and authorised the campaign with it stated; it is carried as unresolved in OWN-14).
