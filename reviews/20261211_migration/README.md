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
- `NEON_MIGRATION_REVIEW.md` (+ prompt): focused review of documentation and coordinator on a complete bundle
  (74 KB, 20 files, end marker confirmed). Corrected: overstated wording in README, PLAN, FINDINGS and the
  hypothesis table (a marked rate is not "composition", cross-voice access is INCONCLUSIVE, the shuffled arm is not a
  valid control for emphatics); AGENTS.md (public repository, read-only sessions, unified-memory and pytest traps,
  one-entry canary, no second reviewer = HELD); a self-contradictory sentence on commit ids; what in the tree is a
  historical record and what the workers execute; peer snapshot, ledger reinstall and worker-1-only readouts; the
  two-agents-two-checkouts plan (replaced by one coordinator plus a broker, not built); the wrapper (kernel lock
  where available, no takeover race, timeout with kill, clean tree and outside output in write mode, argument-size
  limit, failure class). Not done: the broker and the tick wrapper (design only); per-arm false alarms and
  intervals in FINDINGS (pointer to the report instead of copying numbers by hand).
