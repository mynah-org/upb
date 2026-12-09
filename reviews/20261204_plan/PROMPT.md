# Co-design the overnight and weekend research programme (both GPU workers)

You are the campaign's independent scientific co-researcher. The owner wants you to **design and challenge** the
execution plan, not approve the coordinator's queue.

Inputs:
- `../evidence/`:
  - your own audit and training plan from this evening (`INDEPENDENT_EXPERIMENT_AUDIT.md`, `NEXT_TRAINING_PLAN.md`);
  - the coordinator's cross-review;
  - the live queue state (`QUEUE_STATE_2030UTC.txt`);
  - the late facts (`ITEM1_AND_LATE_RESULTS.md`).
- The full raw-evidence snapshot from your audit, read-only: `../../20261204_audit/evidence/`. It holds the code,
  configs, preregistrations, run directories, the donor atlas, the roadmap, the earlier reviewer proposals in
  `notes/integration/`, IDEA_INVENTORY and the session handoffs.

Rules: no network, no execution. Cite files. Distinguish established facts from proposals.

## The owner's two primary deliverables

1. A better integrated UPB model: an alpha / beta candidate.
2. Meaningful progress toward a genuinely universal phonetic backbone.

Today was mostly spent on G2P provenance, evaluation and infrastructure fixes. These must not replace the scientific
objectives. Avoid new unbounded evaluator or infrastructure campaigns. The GPUs must not sit idle waiting for
decisions, reports or the owner's listening.

## Design two concrete tracks

**Worker A (DGX1): Universal Phonetic Backbone**
- Complementary donor-language acquisition, with a concrete initial donor pilot. Include the option of starting from
  the original English 24-layer model as well as Mixed23. Name the checkpoints exactly as they appear in the evidence;
  where the English artifact must be registered first, say so.
- Compositional phonetic representation and cross-language reuse.
- Recover promising architectural ideas from the earlier reviewers and from your own reviews, and turn them into
  runnable experiments.
- Prefer experiments that advance the backbone over repeated measurement of known limits.

**Worker B (DGX2): Integrated UPB alpha / beta**
- Consolidate the independently supported improvements: acquisition, encoder realignment, guidance, prompt
  preparation, EOS.
- Integrate the compatible ones and validate multilingual preservation and acoustic quality with STIT. Take into
  account the per-item replay damage revealed by item 1, which the pooled gate missed.
- Produce a usable internal candidate. A compact listening comparison comes only after automated evaluation.

## For each worker, specify

- **Ordered execution queue for tonight and tomorrow:**
  - what to keep, reorder or cancel among the queued jobs;
  - exact parent checkpoints;
  - datasets / manifests;
  - training configurations;
  - GPU-hour budgets;
  - dependencies;
  - expected completion times (use the measured rates in the run directories).
- **Conditional branches:** what runs next if an experiment PASSES, FAILS or is INCONCLUSIVE, with the decision rule
  for each.
- **Ready-to-run alternatives** if a dependency is blocked.
- **Total budget:** at most about 10 GPU-hours per worker before the next review checkpoint (Saturday midday).
- **What the coordinator may execute autonomously** within the budget, and what needs the owner's or a new review's
  decision.

Also state:
- what evidence would make you change the plan at the Saturday checkpoint;
- the single most important question each track should answer by Sunday.

## Deliverables (in your working directory)

- **`EXECUTION_PLAN.md`:** both tracks, queues, branches, budgets, autonomy boundaries.
- **`QUEUE.tsv`**, with columns: worker, order, id, parent, data, config, gpu_h, depends_on, decision_rule, on_pass,
  on_fail, on_inconclusive.
