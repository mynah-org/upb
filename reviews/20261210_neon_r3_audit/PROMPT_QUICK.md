# Fast code review — revision-3 training code and its tooling (bug hunt)

You are a senior ML engineer reviewing NEW code written today for a flow-matching TTS research project (PyTorch).
This is a quick, focused BUG review, not a research review. Three defects were already found today only when the
GPU smoke ran (listed in `records/ACQ_READOUT_tail.md`, last sections): we want the remaining ones found by reading.

## Rules
READ-ONLY bundle. Read files only; create or modify nothing; run no Python. Paths and names are scrubbed.

## What to review (priority order)
1. `new/upbn/objective3.py` — fixed loss weight (FixedLogVar), native_loss3, contrast_terms3 (true / twin text with
   shared dropout, voice dropout, noise, timestep; flow_diag only), anchor_terms (function-space anchor to a frozen
   parent), frame_selection, history noise, RNG snapshot / restore, grad_report.
2. `new/upbn/acquire3.py` — the revision-3 acquisition trainer (scopes, optimizer groups, EMA, resume, anchor
   teacher, samplers, telemetry, checkpoint payload). `new/upbn/train3.py` — wrapper that monkeypatches the
   revision-2 base trainer (NOT yet run on GPU: review it with particular care).
3. `new/v3/` — `run_acq3_train.sh`, `run_acq3_smoke.sh` (preflight check), `retro_terms.py` (retrospective
   fixed-weight losses with common random numbers), `split_table.py` (SELECT / REPORT halves readout),
   `analogy_audit.py`, `twin_separation.py`, `wait_files.sh`.
4. `new/ops/serial_gate.py`, `new/ops/rewire_smoke_hybrid2_20261210.py` (queue files edited under flock),
   `new/acq/interp_ckpt.py` (checkpoint interpolation), `new/acq/reuse_table.py`.
5. `new/tests/` — do the tests really exercise the paths they claim? Which paths of acquire3.main / train3 have
   no test at all?

`reference/` holds the revision-2 code the new code imports or wraps (acquire.py, train.py, encoder.py,
run_acq_eval.sh): read it where needed to check an interface; do not review it for style. `records/` gives the
intended behaviour (`CORRECTED_CAMPAIGN.md`: fixes table and stages).

## What we want
Concrete defects only, each with file:line, the failing scenario (inputs / state -> wrong result or crash), severity
(BLOCKER = wrong training or wrong numbers silently; HIGH = crash or resume / provenance break; MEDIUM; LOW), and a
minimal fix. Look in particular for:
- silent scientific errors: a term not actually synchronised between true and twin passes; a generator advanced in
  one code path and not another (resume, eval, anchor on / off, contrast on / off); dropout or train / eval mode of
  the frozen teacher; gradients flowing where they must not (teacher, loss weight, detached targets) or NOT flowing
  where they must; masks / padding in frame selection and in the per-dimension flow loss; mean over wrong axis;
  anchor rows vs donor rows indexing; per-row voice dropout; history noise applied to targets instead of inputs;
- resume: state that is not saved / restored (sampler, EMA, clip statistics, teacher, generators, lr schedule),
  mutation of shared objects (one such bug was found today), EMA / raw confusion;
- scope handling: modules trainable that should be frozen and vice versa; optimizer groups vs clipping vs EMA sets;
- train3.py monkeypatching: wrong signature, patched symbol not the one the base trainer actually calls, state
  dict key changes that break strict loading or checkpoint compatibility;
- shell scripts: quoting, set -e pitfalls, a check that can pass when it should fail (a green gate that does not
  exercise the path), exit codes;
- queue / gate scripts: lock handling, atomicity, races with the worker, deadlock (an entry released but never
  runnable keeps the gate busy forever — this happened today), crash on missing files;
- readout tools: wrong denominators, items silently dropped, SELECT / REPORT leakage, legacy-schema branch,
  interpolation of non-float tensors / buffers / EMA, key mismatches.

## Output (Markdown on standard output)
1. Verdict in 5 lines: is the revision-3 trainer safe to use for a 1,000-step training run now?
2. Findings table sorted by severity: id, severity, file:line, defect, failing scenario, minimal fix,
   confidence (CONFIRMED by reading the code path end to end / PLAUSIBLE).
3. Untested paths that deserve a test before the next stage (max 10, concrete).
4. Anything in the three fixes made today (records tail) that is wrong or incomplete.
Be specific and brief; no general advice, no praise.
