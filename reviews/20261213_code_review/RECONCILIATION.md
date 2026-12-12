# Reconciliation of the independent code review of 2026-12-13 (new tooling of 12 December)

Reviewer: Neon, high effort, static reading (prompts and answers beside this file: `NEON_UPB.md`, `NEON_STIT.md`).
Every finding was checked against the code before it was accepted. PATCHED = corrected, with a regression test
where one is named; it is not VERIFIED until the corrected code has run in its real use.

## What the findings change in results already published
- **`stit.select` scored repeated units inside a row as first examples (STIT finding 1)** and the coverage subset
  `P1` of the French round was selected with that version. `P1`'s MEASURED properties (coverage tables of
  `docs/SUPERVISED_TRACK.md` 11-11.2) are unaffected — the description is a separate function — but `P1` is not the
  optimum of the documented objective. The running arms are not changed; the corrected selector is used from the
  next subset on, and `docs/DATA_OUTCOMES.md` records the selector version per run.
- Nothing else changes a published number: the verdict tool's two-sided rule did not bite in cycle NC1 (the
  never-trained arm is at 5; no arm is below it by more than 18); the preservation tables were made from
  single-condition readouts; the matched panel's reported memory figure was not used in the documents (the loader's
  1.56 GiB comes from the parity check, a process of its own).

## UPB (`NEON_UPB.md`)
| # | finding | disposition |
|---|---|---|
| 1 | verdicts: two-sided "within the spread of the absent level" called a count below it PARTIAL | PATCHED (one-sided), test |
| 2 | verdicts: a joint measure never checked that its control arm reads absent | PATCHED (UNSUPPORTED when the control is within the spread of the threshold), test |
| 3 | verdicts: unknown capability kind took contradictory branches | PATCHED (refused), test |
| 4 | verdicts: rows with nothing read or scored counted as zero | PATCHED (no measurement), test |
| 5 | verdicts: incomplete count validation; margin crashed on missing counts | PATCHED, test |
| 6 | launcher: a trailing option could override what the guards had checked (donor manifest, output directory, parent) | PATCHED (`upb_guard_args`: launcher-owned options and their abbreviations are refused), test |
| 7 | launcher: step counts read differently by the shell and the trainer (012, empty, `--step`), smoke cap raisable through the environment | PATCHED (plain positive integers only, fixed cap, abbreviations refused), test |
| 8 | launcher: a passing gate of ANOTHER stage was accepted; trainer files unknown to the pinned list were not noticed | PATCHED (the stage is named and must match; extra trainer files refuse), test |
| 9 | launcher: partial donor overrides accepted; a resume rewrote the provenance file | PATCHED (all or none; resume writes its own record) |
| 10 | matched panel: models of the previous system stayed on the GPU (`locals().pop` does nothing) | PATCHED; the published table does not use that memory figure |
| 11 | matched panel: modules imported by a baseline are reused by the third system | ACCEPTED AS A STATED LIMIT (documented in the tool); loader parity is tested in its own process. A subprocess per system is the clean fix, not done |
| 12 | matched panel: frame count recomputed, speaker "None" | PARTLY (speaker fixed) |
| 13 | preservation table: several conditions in one readout overwrote each other | PATCHED (one named condition is tabled) |
| 14 | fetch from the peer: an interrupted transfer was later taken as complete; unreachable peer read as "not ready" | PATCHED (`fetch.sh`: temporary directory, file-count check, errors distinguished) |
| 15 | preservation scoring: unchecked preparation failure, crash on an empty list or a missing floor, floors of different panels printed as one | PATCHED |
| 16, 17 | `retain`: reported FAILED when the last generation was already converted; would have converted a set-aside failed generation | PATCHED |
| 18-21 | analysis: empty file list left behind by a failed run; current directory used when a generation had no audio; frame-cap count read from the wrong field; failures ignored and the DONE marker written anyway | PATCHED (an analysis with a failed step writes INCOMPLETE, not DONE, and exits non-zero) |
| 22 | merge: an EMA tensor present in one arm only stayed unmerged | PATCHED (refused) |
| 23, 24 | merge: group norms left out unchanged tensors; report path assumed a three-letter extension | PATCHED. The cosines reported for the NC1 merge are per group and were not affected; relative norms of groups with unchanged tensors were overstated |
| 25 | dose builder: prompts were drawn from all of a reader's recordings | NOT A LEAK IN PRACTICE, PATCHED ANYWAY: the trainer and the evaluator assign prompts inside the manifest they are given and ignored the written field; the field is no longer written and a reader with a single row in a subset is refused |
| 26-28 | dose builder / curves: path filter on the raw line; held-out texts not excluded in the curves; COMPLETE with an empty development set or no subset | PATCHED. The published curves excluded the evaluation READERS only; texts shared with other readers were not excluded (to be recomputed with the corrected tools) |
| 29-31 | parity check: crash when the first precision failed, sampling steps not forwarded, sample rate not compared | PATCHED |
| 32, 33 | loader: negative stop countdown, temporary directory left behind, unvalidated precision | PATCHED |
| 34 | queue entries: an estimate of 0 was dropped, unquoted values | PATCHED |
| suspicions | seeds of the preservation step (verified: the launcher's seed 11 plus the step's 29 give two seeds, 200 generations for 100 rows); zero initial row of an appended language (verified in the encoder); joint verdicts ignore twin false alarms (true: reported beside the verdict, not part of the rule) | no change |

## STIT (`NEON_STIT.md`)
| # | finding | disposition |
|---|---|---|
| 1 | repeated units in a row over-counted | PATCHED, test (see above for `P1`) |
| 2 | held-out texts compared without normalisation; unknown exclusion keys ignored | PATCHED, test. The French build passed normalised IPA strings and its independent leakage check found none |
| 3 | a cell validated without negative controls or in the pair mode | PATCHED, test |
| 4 | sentinel for missing evidence distorted the threshold and inverted the reported rates | PATCHED (one decision function for fit, rates, controls and `judge`), test |
| 5-7, 11-13 | tie-breaking, non-monotone gain, crash on empty selections, retention profile without units, biased quantiles, missing speakers | PATCHED with tests, except missing speakers (documented: rows without a speaker share one cap) |
| 8-10 | malformed evidence inputs; joint reading on empty targets or a wrong cell; overlapping target sets | PATCHED, tests |
| 14-19 | tests that passed with a wrong implementation | REPLACED by tests that cannot (asymmetric fixtures, independent expectations) |
| suspicion: ties among tokens without evidence inflate the AUC | KEPT AS IS: the gate also requires balanced accuracy, which counts every miss |
