# Independent second review — is the corrected revision-3 (R3) trainer right NOW?

You are a senior ML engineer (PyTorch, flow-matching TTS training). Another reviewer ("Neon") audited this code
today; the author then verified its findings and changed the code. You are the independent second opinion. The
question that matters: **is the code as it stands now correct, and do the fixes really fix what they claim?**
A GPU budget (the "R10 bridge": two 1,000-step runs) is on HOLD until this is settled. Be adversarial; do not
defer to Neon or to the author. Where they agree with each other and are both wrong, say so.

## Rules
READ-ONLY. Do not modify, create or delete any file; run no training, no GPU, no network. You may read files and
run read-only shell commands (cat, grep, sed -n, diff, wc ...). Python is allowed only for pure reading /
arithmetic; do not import the project's modules (their dependencies are not installed here). Paths and names are
scrubbed.

## Bundle
- `r3/upbn/objective3.py`, `r3/upbn/acquire3.py` — CURRENT corrected trainer (the code to judge). `r3/upbn/train3.py`
  is deliberately blocked (refuses to run); review only whether the listed defects are the right ones.
- `r2/upbn/{acquire,train,encoder}.py` — historical revision 2, imported by R3 (interfaces: `T.assemble`,
  `T.collate`, `T.EMA`, `T.make_model`, `T.lr_factor`, `flow_rng_state`, encoder `add_language`, ...).
- `pocket/samplers.py` — upstream LSD flow objective (learned log-variance `w_s_t`, `p_equal`, `distill_prob`,
  private `_skip_rng`); `pocket/builders.py`, `pocket/weights_loading.py`.
- `r3/v3/` — launcher `run_acq3_train.sh` (with recovery of interrupted runs), `run_acq3_smoke.sh` + verdict module
  `smoke_check.py` (version 2), CPU bit-exact resume experiment `run_acq3_cpu_resume.sh`, `wait_files.sh`,
  `retro_terms.py`, `split_table.py`, analysis tools. `r3/ops/` — `serial_gate.py`, `qretry.py`, `qhold.py`,
  `qadd.py`, `queue_worker.py` (shared coordinator, NOT changed), `power_recover.sh`, the queue entries of the held
  R10 arms. `r3/acq/` — interpolation, reuse table.
- `tests/` — current tests (45 torch tests pass on the worker CPU; gate / table tests pass).
- `diffs/` — `fix_commit_3435b28.diff` (tools), `fix_commit_c324911.diff` (trainer + preflight after the audit),
  `fix_commit_8237090.diff` (a defect introduced BY the previous fix, found by the smoke), and the current exact
  diff revision-2 trainer -> R3 trainer.
- `neon/` — the two Neon reports. `records/VERIFICATION.md` — the author's finding-by-finding verification and
  actions (read this to know what was claimed fixed). `records/CORRECTED_CAMPAIGN.md` — intended experiment.
  `records/checkpoint_schemas_before_fixes.json` — tensor names / shapes of real checkpoints (taken before the fixes).

## Tasks
A. **Fix verification.** For every Neon finding the author marked fixed (D-01..D-13, F01..F33 as listed in
   `records/VERIFICATION.md`): is the fix present, correct and complete in the CURRENT code? Verdict per finding:
   FIXED / PARTIAL / NOT FIXED / FIX INTRODUCES A NEW DEFECT, with file:line. Also judge the author's two
   rejections (F08, F13) and the decision NOT to change `queue_worker.py`: right or wrong?
B. **New defects in the new code.** The fixes added substantial code today (one regression was already caught by
   the smoke). Read the current `acquire3.main` end to end as it would execute for: (1) a fresh joint-scope run with
   the twin margin (R10-FLAT-A4K command line in `r3/ops/entries_worker1_R9d_R10.json`); (2) a fresh joint-scope
   run with `--donor-share 0 --batch-size 4` (R10-FLAT-A0); (3) the smoke's stop-at-3 then `--resume`; (4) a
   power-cut restart through `run_acq3_train.sh` (dir with checkpoint_000500.pt and no results.json; dir with no
   checkpoint; dir with results.json); (5) `--allow-existing-language` with the anchor on. Look for: use of a name
   before assignment, ordering bugs (e.g. `clip_stats`, `history`, `step`, `last_step`, `language_known`, `ck`
   after `del ck`), resume validation that refuses valid resumes or accepts invalid ones (`RESUME_LOCKED`,
   `locked_options`, `options_diff`: types after JSON / torch round-trip, e.g. tuples vs lists, floats, None),
   `truncate_log` on real telemetry / progress lines, evaluate / save ordering and duplicated or missing
   evaluations, RNG stream changes introduced by the fixes (does the corrected code consume exactly the same
   random numbers as before in the no-anchor / no-contrast case? does restoring generator state around the
   backbone and flow head change anything for a deterministic backbone?), the new `p_equal` scaling of the margin
   (is `model.flow.p_equal` the right attribute on the real LSD class? is the gradient scaled as intended?), the
   more general `FixedLogVar` (state-dict keys identical to the real `w_s_t` module? strict load of R2 and R3
   checkpoints in both directions? buffers moved with `.to(device)`? deepcopy for the teacher?), per-row voice
   dropout change, `module_params` with tuple attributes, `write_json` atomicity.
C. **The smoke verdict (`smoke_check.py` v2) and the CPU experiment.** Can either still pass when something is
   broken, or fail when everything is right (flaky)? Check: thresholds (3x spread of three straight runs with
   floor 1e-7; 5 % of one lr step: 5e-7 backbone, 1e-5 encoder / EMA — observed resume differences earlier today
   were up to 3.8e-7 model, 1.1e-6 encoder); the fixed-weight identity `flow == 0.75*flow_diag + 1.0*flow_distill`
   (is it exactly what the real `LSD.loss` returns at log-variance 0 in TRAIN mode, including the `/ D`
   normalisation and the `distill_prob` division, and with `--flow-batch-multiplier 4`?); telemetry keys actually
   written by `acquire3.py` for runs J and Z (`twin`, `anchor_z`, `donor_passes`, `twin_scale`,
   `grad_norm_by_group` on every logged step?); `loaded` weights reconstruction; whether the CPU experiment's
   comparison is complete (anything in the checkpoint payload not compared? `clip_stats`? `config`?) and whether
   CPU multi-thread arithmetic can make it INCONCLUSIVE for a correct trainer.
D. **Is R3 the intended experiment?** Compare the current R3 objective for the two R10 arms with revision 2
   (`diffs/acquire_r2_vs_acquire3_now.diff`, `records/CORRECTED_CAMPAIGN.md`): list every remaining difference
   between R10-FLAT-A4K and the historical A4K recipe, and between R10-FLAT-A0 and the historical replay-only
   control, declared or not. Is "the A0 pair isolates the fixed loss weight" true as coded?
E. **Tests.** Which of the current tests are still vacuous or test a stand-in that hides a real-path difference
   (toy `Flow` vs real `LSD.loss`; toy backbone)? Name the 5 highest-value missing tests.

## Output (Markdown, final answer)
1. Verdict (max 8 lines): safe to release the R10 bridge once the CPU experiment and the v2 smoke pass? If not,
   exactly what blocks.
2. Table for task A (one line per finding).
3. New defects (task B-E), sorted by severity (BLOCKER / HIGH / MEDIUM / LOW), each with file:line, the concrete
   failing scenario, and a minimal fix. Mark CONFIRMED (path read end to end) or PLAUSIBLE.
4. Disagreements with Neon and with the author's verification.
5. Missing tests (max 5).
No praise, no general advice.
