# Migration to the standalone repository (2026-12-11)

- `ONBOARDING_TASK.md`: the task given to a fresh agent with no earlier context.
- `onboarding_run1/`: its answer through `tools/coordinator/run_agent.sh` (read-only). It reconstructed objective,
  architecture, findings and limits, the validation order, the ledger and the next task from about 25 files. Its six
  documentation defects were corrected in the following commit, except one that is a record: the second
  implementation review's "missing test files" (a bundle artefact, already rejected in the ledger as LI2-01).
- History audit and what stays outside git: `../../docs/reproducibility.md`, `../../docs/provenance/`.
- `MIGRATION_REVIEW_TASK.md`, `migration_review_luna/`: independent read-only review after the first public push
  (8 findings). Corrected: the wrapper's stale lock, cleanup and relative paths; the fallback claim; third-party
  notes (STIT copies, CLDR-derived tables); a stale pointer; the commit map gains dates and subjects. Not a breach:
  `private_mapping.json` is the unblinding key of a blind listening test over public corpus item ids (explained in
  `THIRD_PARTY.md`). Kept by the owner's decision: machine paths and run metadata in historical records. By design:
  worker-side wrappers hard-code the workers' layout.
