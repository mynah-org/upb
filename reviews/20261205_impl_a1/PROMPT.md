# Independent implementation review before a GPU run: A20H-v1 (hybrid segment + modifier lane) and B20M (B20A mechanism: phonetic supervision vs Tamil-domain adaptation)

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

## Specific questions
- **A20H-v1.**
  - The design (HybridCPE: factorised base with the pharyngealised column zeroed, plus a gated same-length
    output-space event lane):
    - Does it test "an explicit modifier lane enables composition onto an unseen conjunction" under both preregistered
      A20P branches?
    - Is the within-row × context-class lane permutation an adequate equal-capacity control?
    - Is the reuse of the factorised encoder A20-enc-ho, after a bitwise regeneration gate, valid as the fac arm?
  - Check two claims: zero-lane bitwise parity, and "the lane moves only pharyngealised positions".
- **B20M.**
  - **Arm (ii) neut.** Same rows and audio, with ɻ→r in the labels; 1,015 consumed rows carry ɻ audio. Does this
    isolate label-level phonetic supervision from Tamil-domain exposure?
  - **Arm (iii) nor.** ɻ-free Tamil rows plus replay, at 72 % Tamil dose. Is the declared dose shortfall acceptable,
    or does it confound the domain-adaptation estimate?
  - **Arm (iv), frame-matched replay.** It is BLOCKED by the ±2 % rule (replay rows are 9–11 s vs Tamil 6 s). Is
    reporting the historical mismatched replay control (+22.6 % consumed frames) as a labelled reference acceptable?
    Or must arm (iv) wait for a short-utterance replay pool?
  - **Loader replica.** Is the replica, which reproduces the retained counts 5,657 / 5,346, sufficient evidence of
    matched exposure?
- **LM2 compliance.** A previous review found that the shared paired scorer:
  - dropped universally-missed tokens;
  - used unequal complete-case supports;
  - used item-only intervals.

  Check that `common/ta_contract.py`, `a20h_an` and `b20m_an` (v2) fix all three, and that they score only validated
  (pair, position) cells.
