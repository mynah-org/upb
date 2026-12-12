# Independent verification policy (owner's decision, 2026-12-13; applies to UPB, STIT and mynah-s2s)

**Rule.** A new or materially changed component that can affect scientific conclusions, model quality, dataset
selection, experimental validity or execution safety is reviewed by an independent reviewer BEFORE its results are
authoritative. Until then its results are PROVISIONAL and are labelled so. This holds whoever wrote the code — a
person, Fable, Codex, or the reviewer model itself. Passing unit tests, a successful run and the implementer's own
confidence are not evidence of correctness; neither is agreement between two agents.

## What needs a review (proportional to risk)
| risk | examples | required |
|---|---|---|
| HIGH — can silently change a verdict, a selection, what is trained or what is spent | scorers, identity / joint rules, verdict tools, calibration, dataset selectors and exclusion logic, trainer objectives and recipes, launch guards, budget and gate code, checkpoint derivation, release exports and loaders | independent review + the checks below; results provisional until reconciled |
| MEDIUM — can break a run loudly or mislabel a report | queue specs, analysis wrappers, report builders | self-review with tests; independent review when it feeds a published number |
| LOW | documentation, formatting, read-only helpers | none |
A reviewer is independent when it did not write the component and receives the code and the evidence, not the
author's conclusion. Command: `agy -p "$(cat PROMPT.md)" --effort high` (prompt under 150 KB; split otherwise);
prompt, answer and reconciliation are stored under `reviews/<date>_<subject>/`.

## What a high-risk component must show, where applicable
1. **Known-answer fixtures and an independent reference calculation** (the expected number computed another way in
   the test, not by calling the function twice).
2. **Adversarial edge cases and negative controls**: empty inputs, missing observations, deleted tokens, a control
   that must read "absent", unknown options, values at and beyond each threshold.
3. **Regression tests demonstrated to FAIL on the defective implementation** — run the new tests against the
   source as it was before the fix and store the list of failing tests (`reviews/.../reproduction/`).
4. **Denominators, missing observations and failure handling** stated and tested: what is counted, what is dropped,
   and that a failure cannot be read as a zero or as success.
5. **Cross-repository integration checks** when a component of one repository consumes another's (UPB on STIT):
   an end-to-end check with the pinned commit, not only each side's unit tests.
6. **Retrospective impact** when a defect is found: every experiment, metric, verdict, comparison and release
   candidate that used the component is listed and marked VALID (shown unaffected), SUPERSEDED (recomputed),
   INVALID, or REQUIRES RE-EVALUATION. Prefer CPU rescoring of kept generations over new GPU training. For a
   running job: decide harmless / invalidating / needs intervention, and say which.

## Reconciliation (how a review is closed)
Each finding gets a disposition: reproduced and fixed (minimal fix, with its test), accepted as a stated limit,
deferred with a reason, or rejected with the evidence. Critical and high findings are REPRODUCED against the
original code before they are fixed. Fixes of critical findings and their tests get a focused follow-up review.
Nothing is VERIFIED by a review alone: PATCHED becomes VERIFIED only with executed evidence.

## Where the status lives
- Findings: the audit ledger (`reviews/20261210_neon_r3_audit/`), one entry per defect, with its status.
- Components: `docs/REVIEW_STATUS.md` — one row per high-risk component: reviewed or not, by which review, open
  findings, and therefore whether results that depend on it are authoritative or provisional.
- Results: a readout that used a component whose review is pending says PROVISIONAL next to the number.
STIT and mynah-s2s reference this document from their `AGENTS.md`; STIT keeps its own status in
`docs/capabilities.md` (the status column) and its changelog.
