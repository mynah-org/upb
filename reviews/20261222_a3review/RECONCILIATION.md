# A3 steering review reconciliation (2026-12-22)

Reviewer: OpenCode wrapper, REVIEW_MODEL opencode/muse-ember-1.1-free#max,
read-only contract verified by the wrapper (15 read / 5 grep / 1 glob,
workspace hash unchanged, rc=0). Report: a3review.md; prompt in the
exported tree (REVIEW_PROMPT.md, commit 8e80da82 export).
Verdict: PASS WITH FINDINGS.

Classification:
- F1 (self-asserted provenance, no recomputation): CONFIRMED as stated
  by reading. Mitigation adopted: the owed extraction/builder script
  (a3_build_deltas.py, delegated 2026-12-22) computes deltas from the
  actual capture files with file-derived sha256s and a build receipt;
  runner-side recomputation remains NOT implemented and is carried as
  an explicit limitation. Claim ceiling unchanged (PROVISIONAL).
- F2 (factory loaded-record bypass): CONFIRMED NEW. Fix delegated
  (verify at factory construction; construction-time refusal).
- F3 (partial hash cross-check): CONFIRMED, disclosed in receipt;
  accepted with the builder-script mitigation; subset entries must
  declare donor_captures for all estimators to get full binding.
- F4 (unrequested vectors unchecked): CONFIRMED NEW. Fix delegated
  (norms for all present vectors; vector_names == file keys).
- F5 (spec does not lock cells; A2 accepted): CONFIRMED NEW. Fix
  delegated (refuse A2+steering; vector whitelist; exact-layer shape
  from build_gate0b.py specs).
- F6 (real-arithmetic identity, not bitwise): CONFIRMED by reading;
  alpha=0 bit-exact path verified by reading (worker smoke still owes
  the on-device C9 check). Accepted; identity claim stays
  real-arithmetic per DESIGN_A3 sec.3.
- F7/F8 (test gaps): CONFIRMED. Fix subset delegated with the fixes;
  remaining gaps (torch hook branch) are covered only by worker smoke.
- Legacy byte-identity vs pre-change baseline: UNVERIFIED by reviewer
  (no baseline in export). Coordinator note: pre-change tests
  (136 patching tests) pass unchanged on first-person rerun
  2026-12-22 (185 passed combined); golden normalised-spec test
  delegated with F5 fix.
- LOO builder core, C13 absence, raw-mean norms, CLI preflight before
  writes, F6 limitation statements: CONFIRMED sound by the reviewer.

Gate state: A3 batch remains BLOCKED until F2/F4/F5 fixes land +
reconciled, builder script reviewed, and worker smoke (incl. C9
bit-equality) passes. No GPU entry from the unreviewed revision.
