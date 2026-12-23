# Neon High consultation #4 — STIT↔UPB contract audit: findings, blast radius, fix sufficiency

Independent review. Read-only; classify MEASURED (inlined/readable
source) / INFERENCE / HYPOTHESIS. Do not grant GO for pin changes,
training, or deployment.

Background: UPB S69-04 — sec.69-family measurers assumed extended-state
indices (2j+1) while STIT `viterbi_states` returns phone indices;
invalidated sec.69/69b/69c failure reasons and the Part A trigger
(verdicts stand as no-claims). A systematic contract audit followed
(inlined: CONTRACT_AUDIT.md, 625 lines: producer contracts at pin
8b9631f3f872982909d914f60b2b949442844ff, findings F-0..F-38 grouped
STIT bugs / UPB consumer bugs / underspecified seams / calibration,
positive controls, STIT test audit, NOT-verified list).

Already fixed by coordinator after audit (verify sufficiency):
- F-4 (paired_recognition global UNCALIBRATED leak): per-readout set
  via items_of.last_uncalibrated + pair(uncalibrated=...) parameter;
  regression tests test_paired_recognition_leak.py (pass).
- S69-04 five files: s==j convention + _path_score phone-index fix +
  regression test.
- STIT branch fix/phone-spans-contract: canonical phone_spans helper
  + contract test (64 passed with PYTHONPATH=src). NOT merged, UPB pin
  unchanged. Note: that branch base (research/phonetic-backends HEAD)
  diverges from the UPB pin lineage (merge-base 986d853).

Q1 (audit completeness). Which contract classes in the audit remain
unexamined or underweighted (frame-rate conversions between 12.5fps
Mimi / 50fps CTC / STIT bounds clocks; sample/second rounding in
trim tools; EOS terminal-slot semantics in upbn probes; speaker/seed
aggregation denominators in campaign scorers)? Name the single most
dangerous unexamined seam and a cheap probe for it.

Q2 (finding triage). For F-2 (eos_label_dump per-item mapping/logp
switch), F-5 (abstentions as CER 1.0), F-6 (frozen valid-language set),
F-13..F-17 (STIT producer bugs): confirm or refute severity
(DISTORTS vs INVALIDATES) and retrospective scope. Which past UPB
conclusions that cite D1 EOS label sets, paired recognitions, or
independent-content CERs must be corrected vs merely caveated?
What rescoring is possible from stored artifacts without regeneration,
and what is unrecoverable?

Q3 (fix strategy). Canonical phone_spans(path, owner) in STIT (the
audit recommends owner-parameterised spans for the prefix/suffix
owner semantics) vs UPB-local fixes: is adding producer-side helpers
the right hardening, or does it proliferate conventions? Assess the
branch-divergence problem: how should the pin bump be executed
(cherry-pick onto pin lineage + metric-compat diff vs rebase), and
what compatibility evidence would you require (metric deltas on
stored artifacts, byte-identical outputs on pinned fixtures)?

Q4 (Part A / sec.69 rerun sufficiency). The audit's F-3 lists Part A
defects beyond the encoding bug (viterbi-None crash, zero-frame last
phone as omission, +1 offset fork vs eos_replay.classify). Given F-3,
is the planned D0/D1/D2 rerun sequence sufficient to rehabilitate the
acoustic leg and Part A trigger, or must the completeness classifier
be redesigned (posterior-margin criterion calibrated on TRUNC_ONLY
controls) before any rerun is interpretable? State the minimal
calibration battery.

Q5 (process). These bugs share a shape: formally valid output,
semantically wrong. What producer-consumer contract testing regime
would you mandate for STIT↔UPB (synthetic fixtures with known ground
truth per module, convention types, fail-closed validators, mutation
tests)? Which ONE regime element gives the highest bug-detection per
effort, and what should explicitly NOT be built?

End with: confirmed/refuted per major finding, the corrected blast
radius for S69-04-family results, and your verdict on whether the
pin-bump + rerun plan is sufficient or must be extended.
