# Independent implementation review before a GPU run: B-CONFLICT-600 (blocking) and B-LAYER-MERGE (already queued; a finding can still stop its eval)

You are the campaign's independent reviewer. The bundles in `../evidence/` contain code, preregistrations, smoke logs
and REQUIRES / EXPECT specs for experiments that are about to use GPU time. Find what would make each run invalid,
uninterpretable or wasteful **before** it runs. Do not judge whether the hypothesis is likely true.

## Rules
- Read-only outside `out/`. No network, no GPU, no model execution.
- `python3` standard library only. You may run pure-Python parts of the code on the supplied fixtures.
- Cite file:line for every finding.
- Classify each finding:
  - **BLOCKER**: the run would not test the preregistered hypothesis, would be confounded, would mis-score, or would
    write into another arm;
  - **FIX-BEFORE-RUN**: cheap to fix, and it matters;
  - **NOTE**: a limitation to record.
- No person or company names.

## Check, per item
1. **Implementation vs preregistration.** Does the code implement exactly the preregistered arms, controls and
   decision rule? Check the parents and shas, data, configuration, steps, seeds and trainables.
2. **Matching.** Are rows, consumed frames, trainables, optimiser steps, gradient evaluations, prompts, positions and
   sequence lengths matched where the design claims it? Compare what the loader actually retains, not what the plan
   lists.
3. **Isolation.**
   - Every arm writes only to its own directory, and nothing in an arm reads another arm's outputs by mistake.
   - Evaluation-only data (the denylist) never enters training, replay or teacher adaptation.
   - The sealed confirmation panel is never read.
4. **Completeness.**
   - The EXPECT spec lists expected output counts and keys for every stage.
   - Partial outputs cannot be reported as COMPLETE.
   - Dependents require producer readiness by run ID and digest.
5. **Scoring.**
   - Validated evaluator cells only. The denominators are all-expected-token as well as complete-case.
   - Clustering is by speaker, then by item.
   - The decision rule is frozen in machine-readable form.
   - The gate rule v2 categories are kept separate: non-inferiority / material loss / INCONCLUSIVE.
6. **New model or trainer code.**
   - Forward-pass parity with the legacy path when the new component is zeroed: through EOS, on two keys.
   - Correct gradient handling: projection, masking, norm matching.
   - No silent fallbacks.
7. **Cost.** Is the GPU budget realistic? Is there a cheaper smoke that would catch the remaining risks first?

## Deliverable (`out/`)
- `IMPL_REVIEW.md`: per item, a verdict of GO / GO-AFTER-FIXES / NO-GO, followed by the findings with their
  classification and file:line references.
- `FIXES.tsv`, with columns: item, severity, file_line, problem, fix.

## Specific questions from the executor
- **B-CONFLICT-600.** Three arms share identical minibatches.
  - ORD: ordinary optimiser.
  - PCG: PCGrad between the ta and kab groups only; replay is never projected.
  - NMO: the ordinary direction rescaled to the PCG update norm at each step.

  Each row group gets its own forward pass, because the LSD loss frees its graph after the first backward. The losses
  are normalised by the full-batch denominators. Questions:
  - Are the per-group losses and gradients combined exactly as the ordinary full-batch gradient would be?
  - Are the gradient evaluations equal across arms?
  - Is the projection correct (fixtures in `test_pcgrad.py`)?
  - Is the NMO rescaling correct?
  - The mixed-donor dry run showed donor cosines of only +.06 / +.03 (no projection fired). Is the preregistered
    "projection inactive if fewer than 5 % of steps have cos < 0 → INCONCLUSIVE" rule adequate? Is there a cheaper
    pre-check, for example measuring the cosine distribution over 50 CPU steps, that should decide whether to spend the
    84 GPU-min at all?
- **B-LAYER-MERGE.** The CPU smoke shows that sum11 overshoots: halving any layer lowers the training loss of both
  donors and of replay.
  - Is a global norm-matched scalar merge the right control for "layer choice matters", or should the control be per
    layer (the same number of layers halved, chosen at random or by a matched rule)?
  - Is the layer-selection rule truly training-only and frozen before evaluation?
