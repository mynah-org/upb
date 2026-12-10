# UPB fresh-session operating rules

## Canonical state

This directory is the authoritative local research repository. Work on
branch `research/upb`; the historical handoff branch
`upb-dual-dgx-research-20261129` remains as a compatibility reference. Never merge it into the release
repository or mutate V2/V3 release assets. Read, in order, `STATE.md`,
`FINDINGS.md`, `EXPERIMENTS.md` and `PLAN.md` before making a scientific
decision. `EXPERIMENTS.jsonl` is the machine-readable registry.

The immutable Mixed23 parent is identified by the full SHA in `EVIDENCE.json`.
The tokenizer is a separate immutable hash. A specialized checkpoint is valid
only when its parent hash, tokenizer hash, source commit, configuration,
seed, data manifest, trainable parameter count and output denominator are
recorded.

## STIT first (mandatory for every diagnostic, evaluator and data check)

`mynah-stit` (STIT) is the quality infrastructure of this research. Integration branch `integration/2026-12`
(worktree `~/source/personal/mynah-stit-wt-integration`; a copy of its source runs on the lab host under
`~/stit-integration/` through `~/fable-upb-staging/cpu.sh ~/stit-integration/stit_cli.py ...`).

Canonical repository: https://github.com/mynah-org/mynah-stit (branch `main`; not on PyPI). Install:
`pip install "git+https://github.com/mynah-org/mynah-stit@main"`. Training jobs call the preflight helper
`~/fable-upb-staging/jobs/stit_preflight.sh RUN_DIR` (exit 1 = do not start); evaluation outputs get
`~/fable-upb-staging/jobs/stit_regress.sh EVAL_DIR CANDIDATE BASELINE`.

1. Before writing any diagnostic, evaluator, data audit or analysis script, run capability discovery:
   `stit capabilities` (`--format json`, `--search WORD`, `--kind runner|case|schema`). Use or extend what it lists
   (a new rule in an existing rule file, a new gate in a `stit.suite/0` spec, a new external runner writing
   `stit.observation/0` / `stit.recognition/0`) instead of a new disposable script.
2. Generated-audio checks go through `stit regress` (generation manifest `stit.generation/0`, matched items and
   seeds, PASS / WARN / FAIL / INCONCLUSIVE / UNSUPPORTED). Label audits through `stit inventory` (orthography rules,
   count rules), exposure through `stit atlas`, training-audio quality through `stit scan`, evaluator validity
   through `stit contrast-validate` / `stit calibrate-recognition`.
3. A recogniser-, speaker- or probe-based number is used for a claim only where STIT holds a validated calibration
   cell for that language and contrast; otherwise the result is INCONCLUSIVE or UNSUPPORTED, never a model result.
4. Every newly found data defect, generation failure or evaluator weakness becomes a STIT regression or calibration
   case (a test with a synthetic fixture, a rule or fixture under `cases/`, a registry cell, a `case:` capability
   entry), in the same session it is found.
5. Adding STIT as a dependency of the public engine still needs the owner's GO; using it from research scripts and
   queue preflights does not.

## Independent scientific co-research protocol (owner, 2026-12-04; binding)

The coordinator runs operations, but scientific interpretation and research-direction decisions must not rest on one
model. Use Codex Sol (`codex exec -m gpt-6.2-sol -c model_reasoning_effort=xhigh`, sandbox workspace-write with
`-c sandbox_workspace_write.network_access=false`, working dir = its own review dir; launcher `scripts/sol_coreview.sh`)
as an independent CO-RESEARCHER, not a code critic.
- **Trigger a focused review when:** an important hypothesis appears to fail; several alternative implementations fail;
  results contradict earlier findings; the coordinator proposes abandoning a direction; before committing substantial
  GPU time (≳ 4 GPU-h) to a new strategy; after a meaningful block of experiments completes.
- **Input = an incremental evidence snapshot**: the relevant result files, code, pre-registrations and earlier proposals
  for the question at hand (`reviews/<date>_<topic>/evidence/`), never the whole repository again. Ask open questions:
  alternative causal explanations, overlooked mechanisms, creative directions, highest-information experiments. Do NOT
  pass the coordinator's interpretation or preferred solution as the frame.
- **Afterwards:** write a cross-review (agree / disagree / verified by re-reading the numbers), then execute the justified
  follow-ups autonomously within budgets and gates.
- **Never abandon a major UPB direction on the coordinator's own reading** of failed or inconclusive experiments: a
  negative result must narrow the hypothesis space; get Sol's independent reading first.
- Standing research priority: voice-independent phonetic acquisition through fundamentally different mechanisms
  (alternative voice representations, conditioning disentanglement, latent interventions, multi-donor acquisition,
  compositional training).
- **Astra** (`gpt-6.2-astra`) only for particularly difficult unresolved scientific questions needing deeper reasoning,
  with a compact dossier and focused questions — never a broad repository review.
- Rigor, bounded budgets, immutable baselines and the frozen deployment gates are unchanged.

## Scientific rules

- Treat latent change, gradient increase, teacher-forced loss and routing
  isolation as exploratory evidence, never as phonetic correctness.
- Keep frontend correctness, tokenization, acoustic realization, intelligibility,
  EOS/duration, speaker preservation and serving compatibility separate.
- Do not use G2P output as independent acoustic ground truth.
- A promotion-level phonetic claim requires an independently calibrated
  real-speech evaluator or a compact blind/native comparison, held-out words,
  contexts and speakers, neighboring-content checks, EOS/duration checks and
  explicit failure denominators.
- Do not repeat static residual, residual-gain, uncalibrated timeline or small
  LoRA runs without a materially new hypothesis and a valid control.
- Oracle phone timestamps are diagnostic supervision only; they are not an
  inference-time dependency.
- Preserve failed attempts, short outputs, missing outputs and evaluator
  exclusions. Never silently repair historical reports.

## Execution rules

The persistent workers are infrastructure, not a scientific conclusion:

- Worker A and Worker B are optional distributed resources. Their current
  hostnames, runtime roots and tmux names belong in the ignored
  `config/local.env`, copied from `config/local.env.example`.

They use the queue manifests under `queues/persistent_*.json`, runtime ledgers
under `${UPB_RUNTIME_ROOT}`, and the coordinator checkout configured by
`${UPB_COORDINATOR_ROOT}`. Do not manually mark a queue result complete.
Inspect `provenance.json`, `process.log`, result hashes and the runtime JSONL.
`PASS`, `FAIL`, `INCONCLUSIVE`, `FAILED` and `SKIPPED` are intentionally
distinct. A worker may continue after an inconclusive diagnostic, but a failed
command needs diagnosis before retry.

## Versioned execution and preservation

- A worker admission is valid only when the effective Python executable,
  imported source origins, source-file hashes, STIT snapshot, scorer, G2P
  tables/postprocessors, tokenizer, feature schema, parent checkpoint,
  manifest and configuration are recorded. `SOURCE_COMMIT` and human-readable
  operational labels are hints, not proof.
- New queue entries should set the worker's `source_identity` field to a
  host-local source-identity manifest and use `scripts/check_source_identity.py`
  as the executable check. It must fail closed on an import, hash or
  dependency mismatch before any other preflight or main command. A failed
  identity check records `BLOCKED` and never starts the main command.
  Historical entries retain their original provenance and are never
  retroactively rewritten.
- Before synchronizing a DGX, archive its actual source tree, dirty diff,
  queue files and runtime provenance. Preserve the archive hash and member
  count in the research repository. Never overwrite the historical runtime
  tree merely to make a label look consistent.
- Recover remote-only code into a reviewed local branch or a named UPB adapter;
  do not leave a scientifically relevant implementation only in a staging
  directory. Do not merge experimental STIT or trainer changes into a public
  branch without a code review and matched tests.
- After a meaningful transition, commit only the reviewed files in the
  appropriate repository. Keep unrelated dirty worktrees and historical
  evidence untouched; do not use reset/clean as a consolidation method.

## Recovery after compaction or a new session

0. If audited code is involved (revision-3 trainer and its tools): reload the audit ledger first, see
   "Audit ledger and release gates" below. No stage decision before that.

1. Run `git status`, `git log -5` and `python3 -m py_compile scripts/*.py
   scripts/vast_phase1_9/*.py` locally.
2. Read `STATE.md` and, when distributed execution is enabled, compare the
   documented process/queue state with the hosts configured in `config/local.env`.
3. Do not start new work until immutable model/tokenizer hashes and the parent
   checkpoint are verified.
4. If a worker is running, preserve it and its run directory. If it is absent,
   restart only the documented worker command with the current canonical commit;
   never launch duplicate workers.
5. Update `STATE.md`, `NEXT.md`, `PLAN.md`, `EXPERIMENTS.jsonl` and this branch
   in one commit after each meaningful state transition.
6. If a DGX is unavailable, continue CPU-only audit/documentation and do not
   infer a scientific result from missing artifacts.

## Audit ledger and release gates (owner, 2026-12-10; binding)

Findings are not tracked by memory, by the latest failing smoke or by a narrative record. For any code that an
external or internal review has audited there is ONE ledger, and it alone decides whether a stage may start.

- Ledger of the revision-3 trainer: `reviews/20261210_neon_r3_audit/AUDIT_LEDGER.json` (machine-readable, the
  file the gate reads), rendered as `AUDIT_LEDGER.md`. Its source is `build_ledger.py` in the same directory:
  every finding is added or changed THERE, then `python3 build_ledger.py` regenerates both files. Tool and gate:
  `experiments/r9/v3/audit_ledger.py` (`check`, `render`, `gate`). `VERIFICATION.md` stays the narrative record.
- **Reload first.** After every context compaction, restart, waiter notification or session handoff, before
  deciding what to do next: read `AUDIT_LEDGER.md` (status counts and the unresolved list per stage) and run
  `python3 experiments/r9/v3/audit_ledger.py check reviews/20261210_neon_r3_audit/AUDIT_LEDGER.json`. Work from
  the ledger's unresolved findings, systematically, not from the last error message.
- **Every finding gets a stable id** and keeps its source, original severity and description for ever: external
  review points (also the ones marked partial, and un-numbered remarks), our own discoveries, and **every
  regression introduced by a corrective patch as a NEW finding** with `regression_of`. Overlapping findings stay
  separate entries linked by `overlaps`; none is deleted or merged away.
- **Statuses**: OPEN (reported) → CONFIRMED (examined, real) → PATCHED (a correction exists) → VERIFIED
  (correction validated on the final revision); REJECTED (not a defect, rationale); DEFERRED (real, deliberately
  not resolved now: rationale AND mitigation). **PATCHED is not VERIFIED.** VERIFIED needs, on the ledger's final
  revision: a verification text and at least one of regression test, mutation test, execution evidence, each
  present and passing in that revision's evidence. A passing smoke closes only the findings that name it as
  evidence; it never closes an unrelated finding.
- **One final revision.** The ledger names the digest of the deployed `v3/SOURCES.sha256`. Any change to a listed
  source changes the digest: then EVERY applicable finding is re-validated on the new revision (tests and
  mutations `v3/run_audit_evidence.sh`, smokes, CPU resume and power-cut experiments, `v3/run_audit_records.sh`,
  repository tests `v3/make_repo_test_evidence.py`) before any is VERIFIED again. Evidence from an intermediate
  revision is history, not validation. Never deploy while a gate run is in progress.
- **Release gate.** A stage starts only when `audit_ledger.py gate LEDGER <STAGE> OUT.json --evidence-root R9`
  reports COMPLETE on the worker: ledger consistent, no finding that blocks the stage outside VERIFIED / REJECTED,
  deployed sources equal to the final revision, every named evidence file passing and produced by those sources,
  every named test in the passed list. Entries of a gated stage are queued HELD (reason `LEDGER`), carry the gate
  in their preflight, and are released only with `experiments/r9/qrelease.py` against the passing gate file.
  Stages: `R10_RELEASE`, `R10_READOUT`, `C4`, `C5`, `LATER_ARMS`; a new stage adds its blocking findings first.
- **Deferred items** are listed by the gate output with rationale and mitigation; a DEFERRED finding that blocks
  a stage keeps blocking that stage. Do not weaken a threshold or a criterion to turn a finding green: record
  the evidence and propose a separately validated criterion.
- No refactoring campaign for the sake of the ledger: reuse the existing tests, smokes and scripts.

## Artifact locations

Large checkpoints and datasets remain on verified external evacuation trees. The
local branch stores all relevant source code, compact registries and handoff
metadata, not duplicate multi-gigabyte model/data copies. Vast was destroyed;
the evacuated copies are now the recovery source. `legacy_vast_audits/` contains the
small phase audit files and `scripts/vast_phase1_9/` contains the transferred
Vast experimental source.

## Permanent STIT-first measurement policy (owner, 2026-12-04)

Measurement tooling is not a disposable part of each experiment. STIT (`mynah-stit`) accumulates the campaign's
measurement knowledge.

1. **Before declaring an evaluator unavailable or writing a new one:**
   - inspect STIT's capabilities, registry, calibration tools, regression suites and existing implementations;
   - recover earlier UPB measurement work (P5c voicing, Beja vowel quantity, Stage U, Czech ř, Shona labialization,
     Tamil retroflexion, Kabyle contrasts);
   - decide whether to reuse directly, recalibrate, extend, or integrate into STIT.
2. **Two different statements.** "Unavailable" (nothing exists) differs from "exists but insufficiently calibrated".
   Record which one applies.
3. **Prefer STIT-backed measurements** for every experiment (P-DOSE, V-NAT, U7, C-MERGE and later). A missing
   capability is built as a reusable STIT component when appropriate, not as another experiment-specific scorer.
   Inline helpers already written (cluster bootstrap, voicing estimator, per-token probe export) are candidates to move
   into STIT.
4. **Capability matrix.** Maintain `research/upb/STIT_CAPABILITY_MATRIX.md`, covering:
   - contrast × language;
   - acoustic measurement;
   - calibration evidence (real speech, negative controls, held-out);
   - known limits;
   - fixtures and regression cases;
   - STIT status (in STIT / lab-only / missing).
5. **New capabilities** are validated on real speech, with negative controls and held-out examples, before they are
   used as a deciding gate.
6. **Pinned versions.** Both workers run an explicitly versioned STIT (commit sha recorded in every job's provenance).
   Historical results are preserved, and existing metrics and gates are never changed silently. A metric change is a
   new version, and old verdicts stand.
7. **Inventory and integration work runs on CPU.** It must not interrupt GPU jobs, avoids rewrites and new
   infrastructure, and stays local until reviewed, with no automatic push.

## Continuous reproducible research contract (2026-12-05)

Every meaningful run must retain, in the existing queue provenance and
`EXPERIMENTS.jsonl` ledger:

- the hypothesis, competing explanations and the planned discriminating result;
- the actual imported source paths and hashes, Python environment, STIT commit,
  trainer/evaluator revisions, G2P revision, licensing provenance, tokenizer,
  feature schema and parent checkpoint hashes;
- dataset and manifest identity, split/overlap checks, seed, exposure,
  optimizer, training configuration and evaluation configuration;
- evaluator implementation, calibration revision, language/contrast cell,
  thresholds, raw observations, generated artifacts, aggregates and uncertainty;
- separate scientific, engineering and release-readiness conclusions, with
  limitations and the next executable experiment.

An operational label or `SOURCE_COMMIT` is never sufficient when imported
origins and file hashes can be checked. New queue entries must fail closed on
source identity mismatch; a running job keeps its original identity until a
safe job boundary. Historical verdicts are immutable: corrections are appended
with the corrected source and evidence, never silently rewritten.

Before adding or changing a measurement, inspect STIT capabilities and prior
calibration. Validate sensitivity and specificity on independent real speech
and controlled positive/negative interventions. CER/WER, G2P agreement,
teacher-forced loss and latent probes are exploratory unless the relevant
calibration cell qualifies them. Missing coverage is `INCONCLUSIVE` or
`UNSUPPORTED`, not a PASS and not evidence of failure; it must not block an
unrelated eligible experiment. Preserve missing, malformed and failed
observations in the attempted denominator.

Commit tested reusable implementation changes to the canonical repository at
each meaningful milestone. Keep experimental changes isolated from the stable
serving baseline, preserve failed approaches and evidence, and do not create
parallel orchestration or unmanaged worktrees.
