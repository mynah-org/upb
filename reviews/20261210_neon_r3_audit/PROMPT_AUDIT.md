# Adversarial implementation audit — revision-3 (R3) trainer and its actual execution paths

You are a senior ML engineer auditing a PyTorch flow-matching TTS training implementation. This is NOT a research
roadmap review. The single question: **does R3 implement the intended scientific experiment**, on the code paths
that really run in production, before an authorised GPU budget (the "R10 bridge", currently HELD) is spent on it.
Be adversarial. Do not agree out of politeness. Four smoke verdicts failed today before two passed: assume more
defects exist.

## Rules
READ-ONLY bundle. Read files only; create or modify nothing; run no Python; touch nothing outside this directory.
Paths, hosts and names are scrubbed (`/home/user`, `worker-host`). A second engineer will independently verify
every finding before any change: a finding without file:line and a concrete failing scenario is useless to them.
Do not propose weakening any acceptance criterion to make a check pass.

## Bundle
- `r2/upbn/{acquire,train,encoder}.py` — historical revision-2 trainers and encoder (immutable; R3 imports them).
- `r3/upbn/objective3.py`, `r3/upbn/acquire3.py` (R3 acquisition trainer, own `main`), `r3/upbn/train3.py`
  (wrapper monkeypatching the R2 base trainer; NEVER run on GPU yet).
- `r3/v3/` — `run_acq3_train.sh` (production launcher), `run_acq3_smoke.sh` (preflight + check), `retro_terms.py`,
  `split_table.py`, analysis tools, `wait_files.sh`. `r3/ops/` queue helpers. `r3/acq/` interpolation, reuse table.
- `diffs/` — `acquire_r2_vs_acquire3.diff` (exact), `COMMITS.txt`, one diff per commit of today (three of them are
  the fixes made after failed smokes).
- `tests/` — `test_objective3.py` (16 tests, CPU, toy model), `test_upbn_acquire.py` (R2), gate / table tests.
- `evidence_w1/`, `evidence_w2/` — per smoke attempt (failed ones are the `*.failed_*` directories): `smoke.json`,
  effective `config.json`, `train_telemetry.jsonl`, `progress.jsonl`, `results.json`; job logs
  (`smoke/joblog_*`); `checkpoint_schemas.json` (top-level keys, every tensor name / shape / dtype of model, encoder
  and EMA, the stored loss-weight values in raw and EMA, optimizer groups, sampler state) for the R2 parent, an R2
  acquisition checkpoint and R3 smoke checkpoints at steps 3 and 6; `pocket/` (the upstream flow objective:
  `samplers.py` holds the LSD loss with the learned log-variance net `w_s_t`; `builders.py`; `weights_loading.py`);
  `r2/` (R2 smoke / RNG-audit scripts and their recorded results: the origin of the resume criterion);
  `queue/` (`queue_worker.py`, `qadd/qstat/qhold/qretry.py`, `serial_gate.py`, `power_recover.sh`, crontab,
  the queue entries of the R3 jobs and of the held R10 arms incl. their effective command lines).
- `records/` — `CORRECTED_CAMPAIGN.md` (intended behaviour: fixes table, gates, stages), `ACQ_READOUT_tail.md`
  (today's failures and fixes, last sections), `VERIFICATION.md`, `RECLASSIFICATION.md` (the defects R3 must fix).

## Verify specifically (answer EVERY item with a verdict: CORRECT / DEFECT / NOT VERIFIABLE FROM BUNDLE, and lines)
1. **LSD weighting**: initialisation, order of checkpoint loading vs `fix_flow_weight`, the fixed value, exclusion
   from optimizer, from gradient clipping, from EMA, and behaviour on resume. Trace the real sequence in
   `acquire3.main` and in `train3.py` separately.
2. **Can loading a parent checkpoint (raw or EMA, fresh or resume, strict load, teacher deepcopy + load, EMA
   shadow restore, `weights_of`) silently overwrite or re-enable the intended fixed loss weight**, or change the
   effective objective between parents whose stored values differ (0.0675 EMA vs 0.0752 raw)? Is the fixed value
   really independent of what is stored? What does the evaluation / inference path do with these keys?
3. **flow_diag-only contrastive objective** (`contrast_terms3`): correctness of the margin, sign and gradient
   direction (which pass receives gradient, what is detached), masking and normalisation (per frame? per
   dimension? padded frames?), twin symmetry, the frame-selection rule (`frame_selection`, top fraction of
   |z_true - z_twin|: selection on quantities that carry gradient? ties? padding?). Does it match the upstream
   flow_diag definition in `pocket/samplers.py`?
4. **Synchronisation** of every stochastic element between true and twin passes and between student and anchor
   teacher: encoder dropout (incl. per-segment / interaction dropout of the hybrid encoder), text dropout, voice
   dropout / conditioning, timestep, noise, the flow objective's internal generator (`flow_rng_state`), CUDA vs CPU
   generators. Any draw consumed in one branch and not the other (anchor on/off, contrast on/off, logging step,
   eval step, resume)?
5. **Tests vs production paths**: for each test say whether it exercises `acquire3.main` / the real FlowLM / the
   real `model.flow.loss`, or a toy stand-in / an isolated helper. List production paths with no test. Is the GPU
   smoke able to pass while a corrected path is silently inactive (e.g. anchor weight applied to zero rows, twin
   term skipped, history noise off, scope wider than intended)? Check the smoke's own assertions for that.
6. **Trainable scopes**: exact parameter sets for `--scope encoder|selective|joint`, `--selective-layers`,
   `--selective-modules`, `--freeze-modules`; anything trainable that must not be (loss weight, speaker projection,
   Mimi, teacher) or frozen that must train; unintended gradient paths; optimizer groups vs clipped sets vs EMA
   sets vs `grad_report` groups consistent? Compare with the R2 scope code in the diff.
7. **Functional parent anchoring** (`anchor_terms`, teacher construction in `main`): detach semantics, which rows
   are anchored (replay rows only?), alignment of student and teacher inputs after `add_language`, shared
   dropout / randomness (teacher kept in train mode deliberately — is that right for every module, e.g. any norm
   or stateful layer?), what is compared (backbone output z? EOS logits?), masking of padding, EMA vs raw teacher,
   teacher on resume.
8. **History corruption** (`history_noise`): applied to inputs only and never to targets? padding, BOS, EOS
   frames, the voice prefix, teacher-forcing shift, normalised vs raw latent space, train only?
9. **Checkpoint restoration**: optimizer (param order after `add_language`, group lr under the schedule),
   scheduler / warmup, EMA, sampler (`acq_sampler`, stratified per-language samplers), python / CPU / CUDA / flow
   generators, clip statistics, `first_step` logging window, eval-at-save interactions. Name any state that
   exists in memory and is not in the checkpoint.
10. **The numerical resume discrepancy**. Data: all per-attempt `smoke.json` files in the evidence directories
    (resume vs straight, rerun vs straight, per attempt). Distinguish ordinary CUDA nondeterminism from missing or
    incorrectly restored state: what evidence separates them, is the available evidence sufficient, and what
    exact experiment would settle it (e.g. deterministic algorithms, CPU run, comparing the state right after
    load with the saved one, several rerun samples)? Do NOT equate numerical closeness with bit-exact resume.
11. **Is the CLOSE acceptance criterion (states equal, tensors within 1e-4) scientifically justified**, given
    learning rates (encoder 2e-4, backbone 1e-5), 3 post-resume steps, and what a real restoration defect of each
    kind (lost Adam moments, wrong lr step, wrong generator, stale EMA) would produce in 3 steps? Would the smoke
    as written DETECT each of those defects? Propose a criterion that is strict and not flaky, without loosening.
12. **Queue recovery, dependencies, fail-closed behaviour**: `queue_worker.py` dependency handling
    (`depends`, `allow_dependency_status`), what happens to dependents of a FAILED entry, `qretry` limits,
    `serial_gate.py` (today an entry released behind a failed dependency kept the gate busy and the machine idle),
    `rewire_smoke_hybrid2_20261210.py`, `power_recover.sh` after a power cut mid-job, preflight checks that could
    pass vacuously, partial outputs being taken as complete, `wait_files.sh` timeouts.
13. **R10 arms as configured** (`evidence_w1/queue/entries_worker1_R9d_R10.json` + `run_acq3_train.sh`): do the
    effective command lines implement "historical A4K recipe, R3 corrections only" and "replay-only control that
    differs from the historical one in the fixed weight only"? List every unintended difference from the R2
    configuration (defaults changed in R3: `--flow-batch-multiplier`, `--parent-weights`, anything else).

## For every confirmed defect
id, severity (BLOCKER = silently wrong training or wrong numbers; HIGH = crash / resume / provenance break;
MEDIUM; LOW), class (**TRAINER defect** vs **TEST-HARNESS / check defect** vs **QUEUE / ops defect**), file:line,
failing scenario, a **minimal reproducer** (smallest input / state, as code sketch), a **proposed correction**
(minimal diff), and a **regression test that would have FAILED before the correction** (name + assertions).
Mark each CONFIRMED (code path read end to end) or PLAUSIBLE (state what you could not check).

## Output (Markdown on standard output)
1. Verdict (max 8 lines): is R3 fit to run the R10 bridge now? If not, the exact blocking items.
2. Item-by-item answers to 1-13.
3. Defect table sorted by severity, then the per-defect detail blocks.
4. Review of today's three fixes and of the smoke check as it stands: anything wrong, incomplete, or weakened.
5. Missing tests on production paths (max 12, concrete, ordered by risk).
No general advice, no praise, no roadmap.
