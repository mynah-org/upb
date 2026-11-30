# UPB fresh-session operating rules

## Canonical state

This directory is the authoritative local research repository. Work only on
branch `upb-dual-dgx-research-20261129`; never merge it into the release
repository or mutate V2/V3 release assets. Read, in order, `STATE.md`,
`FINDINGS.md`, `EXPERIMENTS.md` and `PLAN.md` before making a scientific
decision. `EXPERIMENTS.jsonl` is the machine-readable registry.

The immutable Mixed23 parent is identified by the full SHA in `EVIDENCE.json`.
The tokenizer is a separate immutable hash. A specialized checkpoint is valid
only when its parent hash, tokenizer hash, source commit, configuration,
seed, data manifest, trainable parameter count and output denominator are
recorded.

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

- DGX1 worker: tmux `upb-queue-dgx1`.
- DGX2 worker: tmux `upb-queue-dgx2`.
- DGX1 collector: tmux `upb-runtime-collector`.

They use the queue manifests under `queues/persistent_*.json`, runtime ledgers
under `/home/gabriele/upb-remote-evacuation-20261129/worker-runtime/`, and the
coordinator checkout on each DGX. Do not manually mark a queue result complete.
Inspect `provenance.json`, `process.log`, result hashes and the runtime JSONL.
`PASS`, `FAIL`, `INCONCLUSIVE`, `FAILED` and `SKIPPED` are intentionally
distinct. A worker may continue after an inconclusive diagnostic, but a failed
command needs diagnosis before retry.

## Recovery after compaction or a new session

1. Run `git status`, `git log -5` and `python3 -m py_compile scripts/*.py
   scripts/vast_phase1_9/*.py` locally.
2. Read `STATE.md` and compare the documented process/queue state with:
   `ssh dgx 'tmux ls; ...'` and `ssh dgx2 'tmux ls; ...'`.
3. Do not start new work until immutable model/tokenizer hashes and the parent
   checkpoint are verified.
4. If a worker is running, preserve it and its run directory. If it is absent,
   restart only the documented worker command with the current canonical commit;
   never launch duplicate workers.
5. Update `STATE.md`, `NEXT.md`, `PLAN.md`, `EXPERIMENTS.jsonl` and this branch
   in one commit after each meaningful state transition.
6. If a DGX is unavailable, continue CPU-only audit/documentation and do not
   infer a scientific result from missing artifacts.

## Artifact locations

Large checkpoints and datasets remain on verified DGX evacuation trees. The
local branch stores all relevant source code, compact registries and handoff
metadata, not duplicate multi-gigabyte model/data copies. Vast was destroyed;
the DGX copies are now the recovery source. `legacy_vast_audits/` contains the
small phase audit files and `scripts/vast_phase1_9/` contains the transferred
Vast experimental source.
