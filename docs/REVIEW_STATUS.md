# Review status of high-risk components (policy: `docs/REVIEW_POLICY.md`; updated 2026-12-13)

> **Pins and installed revisions: `docs/PINS.md` is the canonical record (13 December 2026). Where a revision, pin or "installed" statement below differs from it, this file is historical.**

AUTHORITATIVE = independently reviewed, findings reconciled, fixes shown to fail-before / pass-after or stated as
limits. PROVISIONAL = review pending or critical findings open: numbers that depend on it carry that label.

| component | what depends on it | independent review | status |
|---|---|---|---|
| acquisition trainer, revisions 3-5 (`upbn/acquire3.py`, `objective3.py`) | every acquisition arm | several rounds, ledger; twin term defect D12-16 confirmed | AUTHORITATIVE as an implementation; the twin term's scientific defect is recorded |
| trainer revision 6 terms (detach, twin anchor, retention) | revision-6 pilot | `reviews/20261212_r6_objective/` (reconciled; mutations detected; validated on both workers) | AUTHORITATIVE as an implementation; no GPU arm read yet |
| standalone launchers and guards (`standalone/`) | every new run, budget, gates | `reviews/20261213_code_review/` (9 tests fail on the code before the fix); follow-up review requested | PATCHED twice (first review: 9 failing tests reproduced; follow-up found one critical bypass left open and it is closed, tested through the launcher itself). Two paths are STATED LIMITS: stage and estimate come from the caller's environment — the launchers are not an access control. Third review (`reviews/20261213_code_review/RECONCILIATION_THIRD.md`): GO WITH CHANGES for the guards — no high or critical bypass left, medium and low items and missing mutation tests OPEN; `experiments/nc1/fetch.sh` NO-GO until two defects are fixed (shown not to affect transfers on the present workers). No run used any bypass found |
| cycle runner, analysis, collection, preservation scoring (`experiments/nc1/`) | all NC1 / Track S tables | same review | PATCHED; published tables shown unaffected (single-condition readouts; re-run of an analysed arm gives the same numbers) |
| verdict tool (`experiments/nc1/verdicts.py`) | cycle verdicts | same review (4 tests fail before the fix) | PATCHED; NC1 verdicts recomputed: unchanged |
| identity rule used by the readouts (`experiments/r9/next/identity_calib.py`, `joint_table.py`) | calibrated identity counts of sections 25-29 | deep review of 2026-12-12 (D12-15), regression cases | AUTHORITATIVE for q and z (validated cells); no cell for ħ |
| pair probe scorer (pinned) | "marked" counts | earlier rounds; known limits (measures separation, not identity; failed control for ħ) | AUTHORITATIVE for marking only |
| phone-error recognition stage (campaign scorer, unchanged) | preservation, matched panel, French | not reviewed in this campaign as code; calibrated per language by its real-speech floor | PROVISIONAL as code; languages with floor above 0.30 are UNCALIBRATED |
| merge tool (`derive_merge.py`) | diagnostic merges | `reviews/20261213_code_review/` | PATCHED; the NC1 merge's cosines unaffected, relative group norms overstated for groups with unchanged tensors |
| dose builder, selection curves (`experiments/s1/`) | French subsets, selection statistics | same review | PATCHED; subsets shown unaffected in substance (223 of 235 rows shared with the corrected selector; no held-out text in training); curves SUPERSEDED by `selection_curves_fr_v2.json` (same conclusions) |
| STIT `stit.select` v2, `stit.identity` v2 | data selection; future identity verdicts | `reviews/20261213_code_review/NEON_STIT.md` (12 tests fail on v1) | selector version 4, identity version 3 after the follow-up review (three defects introduced by the first fixes, closed with tests; mutations run). Selections completed so far are unaffected; `stit.identity` is not yet used for any UPB verdict. PROVISIONAL until a consumer uses it end to end beyond the dose builder |
| inference export, standalone loader, parity check | release candidate | same review; parity 12 of 12 with the evaluator | PATCHED (non-critical findings); parity result VALID |
| matched panel tool | G1 against Mixed23 / generation 0 | same review | PATCHED; one stated limit (shared process); the published error rates VALID, the per-system memory figure of that run INVALID (not used in documents) |
| ledger tool and gates (`experiments/r9/v3/audit_ledger.py`) | every gated launch | earlier rounds (ledger) | AUTHORITATIVE |
