# A2 chain review — reconciliation (2026-12-22 night)

Review: `REVIEW_A2.md` (OpenCode muse-ember free, read-only wrapper,
workspace unchanged). Verdict: PASS WITH FINDINGS (F1–F9).

- **F1 (A2 universe not locked to A1)** — VERIFIED closed on this panel:
  A1-rebuild and A2 build receipts both qualify the same 15 pairs
  (identical estimator_universe lists). Latent for other panels; the
  comparison is recorded here and in sec.68's parity note.
- **F2 (wrong-mode delta substitution undetectable)** — FIXED:
  build_a2 now refuses a delta dir whose build_receipt.json params are
  not mode=A2/k=1/layers=[12]; missing/unreadable receipt also refused.
  Pinned by tests/test_build_a2.py.
- **F3 (degenerate decide tests)** — FIXED: heterogeneous fixtures now
  pin median-vs-mean, NEGATIVE upper-CI side, specificity lower-bound,
  floor equality (>=), dose direction. 13 decide tests.
- **F4 (builder oracle)** — FIXED: A2 wrong/zs values + provenance
  asserted; positions/abs-rows already pinned. A1/A2 numeric coincidence
  in the row-linear fixture is documented in-test; real-data parity vs
  frozen A3 deltas measured 0.0 separately.
- **F5 (no build_a2 tests)** — FIXED: tests/test_build_a2.py (happy
  path spec/entry shape, wrong-mode/missing-receipt/missing-delta
  refusals). Smoke-before-batch remains procedural (FIFO queue order):
  only the C9 smoke entry is queued until identity is verified.
- **F6 (stale clone docstring)** — FIXED (header rewritten for sec.68).
  base_of-drop/overwrite paths inherited verbatim from the frozen A3
  extractor; unchanged by design (clone fidelity), noted.
- **F7 (cap fail-open; C9 mean-only)** — C9 FIXED: decide_a2 now also
  requires per-token (matched-j ok-token) equality vs clean_host.
  Cap convention kept identical to frozen a3_decide (numeric finite
  frames only) for estimator parity; malformed frames would surface as
  non-cap items with runner-metadata review at readout time.
- **F8 (same bootstrap seed)** — ACCEPTED: branches are disjoint
  (SUPPORTed vs NEGATIVE), fully deterministic; noted in code.
- **F9 (receipt gains mode; A2 --k ignored)** — ACCEPTED: delta values
  parity is the frozen contract (measured 0.0); --k recorded but
  inert in A2 by runner semantics, production path always k=1.

Suite after fixes: 92 passed (test_a3_build_deltas, test_a3_steering,
test_a3_decide, test_a2_readout_decide, test_build_a2).
Deployed dgx1: activation_patching.py d590aa14 (was stale 4f1dae6d;
now symmetric with dgx2/repo), a3_build_deltas.py (with --mode),
Gate-0B captures + A2 deltas + build_receipt, build_a2/readout_a2 in
/tmp for the smoke/batch runs. Smoke SA-E1-DGX-A2-C9-1 queued on dgx1
(behind sec.66 cells + H1T01); batch queued only after identity reads.
