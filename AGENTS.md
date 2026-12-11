# UPB — instructions for coding and research agents

Read this file, then `STATE.md`. Open other documents only when the task needs them (`docs/INDEX.md`).

## Objective (do not reduce it)
One compact shared phonetic backbone that can ACQUIRE phonetic capabilities from real speech, RETAIN them, COMPOSE
phonetic identities and modifiers (including combinations never trained), and REUSE them across languages and
speakers, with no additional inference-time modules and no per-language models. Pocket TTS is the present
experimental foundation, not the boundary of UPB. Details: `docs/objectives.md`.

## Where things are
- `STATE.md` current state, blockers, next actions · `PLAN.md` priorities · `FINDINGS.md` what is established.
- `upbn/` encoder, schema, trainers (`acquire3.py` = corrected acquisition trainer; pinned revisions on the workers).
- `experiments/r9/` campaign tools: queue tools (`q*.py`), `acq/` readouts, `v3/` audited gate tools, `night/` entry
  generators, `next/` code written 2026-12-11 and NOT yet run on a worker (`next/validation/` = how to validate it).
- `tests/` pure tests plus torch tests · `reviews/` every independent review with its prompt, by date.
- `reviews/20261210_neon_r3_audit/` the audit ledger: `build_ledger.py` (source), `AUDIT_LEDGER.json|md` (generated).
- `docs/` modular documentation · `docs/history/` earlier long-form state, plans and handoffs (append-only records).

## Rules that decide whether work counts
1. Evidence classes: MEASURED, NEGATIVE (for the tested form only), INCONCLUSIVE, HYPOTHESIS. An implementation
   failure does not reject a hypothesis; inconclusive is not negative; an interval containing zero is not equivalence.
2. Every transferred or acquired contrast is reported with target recall AND twin false alarm, alignment coverage,
   paired common-sample results and missing-sample bounds. High recall alone is not capability.
3. A smaller donor-host gap caused by worse donor performance is not voice independence.
4. Comparisons need matched controls (same parent, recipe, seed, panel). Decision rules are written BEFORE results.
5. Gates fail closed. Never weaken a gate or an acceptance criterion to make something pass; keep the failed verdict
   and append the corrected one. A measurement without a validated cell for that language / contrast is INCONCLUSIVE.
6. Ledger statuses: PATCHED is not VERIFIED. VERIFIED needs evidence on the final revision; GPU-dependent findings
   need GPU evidence. CPU tests do not establish GPU correctness. Every regression from a patch is a new finding.
7. Substantive changes to trainer, objective, evaluation contract or recovery code get an independent review by
   another model, which must read the actual source and tests (not a summary). Agreement is not verification.
8. Mutation tests must break a real failure mode; a mutation that survives is a missing test.
9. Reuse existing measurement code (STIT first, then `experiments/r9`, `scripts/`) before writing a new evaluator.

## Safety and authorisation (hard)
- No push, tag, release or publication without the owner's explicit GO each time. No client resources, data,
  checkpoints or credentials. No client, company or person names anywhere.
- Never delete or rewrite evidence, provenance archives, original manifests or checkpoints; never overwrite a parent
  checkpoint. Under `runs/` nothing is removed: move aside. Derived checkpoints are new files with an equality proof.
- Datasets, audio, weights and every model run (GPU or CPU, even random weights) live on the DGX machines only.
  The development machine holds code, notes and pure tests.
- GPU work goes only through the queues and the budget guard: one GPU job per machine, a total GPU-hour ceiling set
  by the owner (`docs/dgx.md`). Never bypass a gate to keep a GPU busy; never run a workload only to occupy it.
- Never kill by pattern (exact PID only). No busy polling: background waiters at intervals of 10 minutes or more.
- Do not modify files used by a running experiment (the workers' deployed trees are pinned by hash).
- Disk: keep at least 100 GB free on each worker.

## Session start
1. `git status`, `git log -5`. 2. Read `STATE.md`. 3. Rebuild and read the ledger summary:
   `python3 reviews/20261210_neon_r3_audit/build_ledger.py` (must print "ledger consistent").
4. If the task touches the workers: `date -u` on the worker, queue state, budget, disk (`docs/dgx.md`) BEFORE acting.
5. Read only the `docs/` file for the task at hand.

## Working
- Tests: `python3 -m pytest -q tests/<file>` for pure files on the development machine; torch tests and anything
  touching checkpoints on a worker (`docs/testing.md`).
- New experiment: hypothesis, matched control, acceptance criterion with recall and false alarm, failure
  interpretation and GPU-hours written first; entries generated HELD; release only after validation.
- New or changed finding: edit `build_ledger.py` (stable ids, never renumber), rebuild, commit code and ledger together.
- Independent review: `docs/agent-workflow.md` (how to call the other reviewer, bundle size limits, sanitising).

## Session end
1. Update `STATE.md` (compact: what changed, what runs, blockers, next action); append detail to the dated notes under
   `reviews/<date>_.../`, not to `STATE.md`. 2. Update `FINDINGS.md` only for evidence-backed changes, with pointers.
3. Rebuild the ledger if findings changed. 4. Commit (English, imperative, body says what and why; the owner's git
   identity; no agent or vendor attribution). 5. Say plainly what was NOT verified.
