# Neon High recheck — corrected prosody contract

Read-only recheck of the actual corrected source and tests in this bundle. No edits, commands, jobs or GO.

The prior review found B1 wrong-source manifest construction, B2 missing `boundary_known`, B3 typed bridge parity,
and weaker receipt/budget tests. The implementation now:

- attaches manifests only from the verified `build_g1_sidecar.py` output;
- carries `boundary_state`, `boundary_events` and `boundary_known` into typed features;
- requires receipt-backed A0 and A1 to use the same phonetic word-boundary policy;
- forwards `boundary_known` through evaluator, serving bridge and inference;
- fails closed on corrupt budget queue elements and invalid authorization types;
- adds regression tests for these cases.

Check whether the three blockers are actually closed, whether the append-only typed lane preserves old configs,
whether A0/A1 remain matched, and whether any blocking defect remains before a worker smoke. Read the actual files,
classify residual issues, and end with `NEON_PROSODY_RECHECK_END` plus `GO`, `GO_WITH_CHANGES`, or `NO_GO`.
