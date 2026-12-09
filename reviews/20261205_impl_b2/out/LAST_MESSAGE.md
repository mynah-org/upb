**NO-GO for both experiments.** Hold all B-CONFLICT-600 arms. Stop B-LAYER-MERGE evaluation and readout, and preserve the queued interference artifacts.

- **B-CONFLICT-600:** NMO can consume a stale PCG log and report a norm match it never achieved. The supplied pipeline stops at PER, before the preregistered decision.
- **B-LAYER-MERGE:** Evaluation can consume a stale build or partial output. The pinned scorer drops tokens every system misses and uses item-only intervals for the decision.

Wrote `out/IMPL_REVIEW.md` and `out/FIXES.tsv` with ten findings and verified file and line references. Ran standard-library fixture checks. The live queue, CUDA behavior, and parity through natural EOS remain unverified.