# Neon High review — EMA causal suite

Date: 2026-12-14. Reviewer: Antigravity `gemini-4-neon-high`, high effort.

Neon reviewed the actual preregistration, variant builder, readout and tests in
five fresh read-only rounds. The first four rounds found and rejected queueing
for concrete defects in rotation geometry, no-op handling, multi-seed pairing,
identity controls, unknown-boundary controls and pause denominators. Those
findings were patched and regression-tested. The final round returned:

**NO MATERIAL BLOCKER — bounded exploratory suite ready to queue.**

The final review verified:

- internal-only rotation with final-boundary holding and multiset preservation;
- schema-identical variant manifests with sidecar-only metadata and relative
  receipts;
- shared sentinel exclusion and `null_known_true` control;
- exact paired denominators, continuous distance and hit-rate 2x2 diagnostics;
- fail-closed sample identity checks, including shape/sample-rate mismatches;
- direct `unknown_boundary - null_known_true` comparison and explicit evidence
  ceiling.

The review leaves two integration checks, performed separately on dgx2 before
queueing: `contract_summary` passes the existing A1 EMA result, and its typed
boundary receipt is the checkpoint/training receipt (`cb5688…4d09`), invariant
with the raw matched result. GPU bitwise determinism remains an experimental
control: if unchanged controls differ, the readout writes diagnostics and
returns `CONTROL_IDENTITY_FAILED`.

Scientific ceiling: exploratory mechanism evidence only. A null result on the
one-word position probe is inconclusive; the uncalibrated RMS envelope does not
prove word-aligned pause placement, phonetic preservation, human-like prosody,
or promotion of A1 over G1/A0.

OpenCode/Muse was attempted through the documented read-only wrapper but the
local `opencode` executable was unavailable (`rc=127`); no paid service was
activated. Neon therefore supplied the independent source-and-test review for
this bounded block.
