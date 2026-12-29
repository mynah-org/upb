# C2 shootout arms receipt (2026-12-29)

Gate path (all fail-closed, nothing trained on refusals):
1. GUIDED10/r10 refused the C2 checkout (3 changed files) — both
   first arms FAILED rc4 in seconds (run logs retained).
2. Registered trainer revision r11 (stage C2PROG11, finding
   G11-01): v11 SOURCES = v10 list with train/objective3/acquire3
   hashes refreshed. Install on dgx1: C2PROG11 COMPLETE.
3. R2 arms refused again: `upbn/progress_labels.py` (new file) not
   in the pinned list. Pinned as 21st file (digest 4e7cfe7d…),
   ledger rebuilt on 507c9e67, TESTS-REPO regenerated, reinstall:
   23/38 COMPLETE, zero regressions. R3 arms admitted.

Arms (500 steps from D3A3000-EMA, seed 23, pilot-identical opts,
labeled D1-clean pools, artifacts in exp/nc1/N28C2A{0,1}-S23):
- A0 (weights 0): COMPLETE, checkpoint payload has NO
  progress_heads key (by construction), telemetry has no C2 terms.
- A1 (weights 1.0/1.0, heads lr 1e-3): COMPLETE,
  checkpoint_000500 carries progress_heads {progress, ending};
  telemetry step1 -> step500 (logged steps): progress MSE
  0.0995 -> 0.00255, ending BCE 0.691 -> 0.0136,
  progress_frames 439 -> 683/step. Teacher-forced fit is strong;
  the pre-registered kill criteria are adjudicated on the
  permanent battery (raw trail/caps, controller OFF) plus
  free-running progress AUC vs clock — not on train loss.

Worker evidence v11 (run_audit_evidence.sh v11 on the deployed
v11 tree): COMPLETE, digest 4e7cfe7d…, 107 passed, 0 failed,
28/28 mutations DETECTED (tests_worker_v11.json in the dgx1
audit tree). Note: the older v3-deployed evidence script is
hardcoded to v3 and overwrote tests_worker.json with an
equivalent v3 run during this session (same tree/tests, COMPLETE);
the parametric repo script was deployed into v11 for the v11 run.

Pending: battery generations (SA-N28-C2BATT{A0,A1}-EMA queued),
paired readout vs kill criteria in SHOOTOUT_PREREG.md.
