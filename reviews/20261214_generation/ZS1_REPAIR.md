# ZS1 repaired generation-only block

Status: preregistered for independent review; no training, deployment or
budget change. Date: 2026-12-14.

## Purpose

Re-run the already registered ZS1 generation-only probe after repairing the
evaluator source contract. The previous three entries failed before audio;
that failure is an execution/tool failure and is not evidence against the
model or the ZS1 hypothesis.

## Frozen scientific specification

- Parents and checkpoints: `W2-HYBRID`, `W2-HYBRID-P2`, `W2-FLAT`, step 8,000,
  EMA weights, exactly as in `reviews/20261213_night/specs/spec_w1_zs1.json`.
- Target worker: **`dgx` / worker 1**. The checkpoints and panel are not
  assumed to be present under the same paths on `dgx2`; no entry is admitted
  there. Checkpoints use the worker-1 paths in
  `reviews/20261214_generation/spec_w1_zs1r.json`.
- Panel: `~/upb-runtime/exp/zs1/panel.jsonl`, the registered 23-language
  development panel and the same language list as the failed attempt. Live
  admission must record its SHA-256, its 464-row roster, the rows surviving
  the duration filter and the prompt-admissibility counts.
- Generation only; no changed thresholds, panel, seed, guidance, or readout
  rules. Scoring remains a separate CPU readout after the generation audit.
- The `gen-lang` runner uses the effective seed list **`[11, 29]`** and the
  fixed duration filter **`1.5 <= duration <= 14.0` seconds**. This is the
  same behavior as the failed specification, made explicit here; it is not a
  post-result change.
- Evaluator: pinned evaluator `0e369e6`; encoder source bundle **`16ceef2`**.
  The prior `c89b99e` argument is not reused because it does not match the
  encoder source hash recorded by these checkpoints.
- Entries: `SA-zs1r-ZS1H-EMA-GEN`, `SA-zs1r-ZS1H2-EMA-GEN`,
  `SA-zs1r-ZS1F-EMA-GEN`, sequentially through the protected standalone
  queue. The fresh output directories are `gen_zs1r`; the failed
  `gen_zs1` directories are preserved untouched. Estimate: 0.40 GPU-hours
  each, 1.20 GPU-hours total.

The concrete committed queue specification is
`reviews/20261214_generation/spec_w1_zs1r.json`.

## Decision rule

The rules are those of sections **20 and 20.1** of
`docs/SUPERVISED_TRACK.md`, with the pre-registered predictions in
`PLAN.md` 13.8–13.9 and 13.12. If the pinned source contract passes and every
expected `results.json` and provenance file is present, the generation block
is execution-valid and can be scored. The audit must be run with the explicit
prefix `SA-zs1r-`; all three entries must be `VERIFIED`, and their
sentence-by-seed rosters must match with explicit `in_manifest`, `chosen`,
`admissible` and `skipped` counts. No partial block is scored. If any
contract, roster, hash, prompt-admissibility or output-integrity check fails,
the block is INCONCLUSIVE and must not be interpreted as a model result. No
result is promoted merely because a queue entry exits zero.

## Independent review and safety

Neon High must review this exact repair specification before queue admission.
The queue and budget state are checked on both workers immediately before
admission; no process is interrupted and no existing output is overwritten.

