# #6c/#6d reconciliation (2026-12-18)

- #6c confirm review (`REVIEW_6CCONFIRM_20261218.md`): FIX-FIRST —
  2 silent-PASS constructions (SKIPPED recorded harm; premature-point
  candidate hole) + pooled-exclusion mechanism + diagnose seed floor.
- Fix pass #2 (`reviews/20261218_eosfix2/REPORT.md`, sha 759e3e8c):
  all 4 blocking items fixed; 5 new discriminating tests (fail pre-fix,
  stash-verified); 82/82 tests pass locally (coordinator-verified).
- #6d confirm review (`REVIEW_6DCONFIRM_20261218.md`):
  **APPROVE-FOR-EXPERIMENTAL-USE** — no blocking silent-PASS/unsafe-
  candidate path in generated validate/export paths; tool remains
  Experimental with tracked follow-ups (diagnose per-cluster incidence
  + labelled-share, n=0 SKIPPED handling, covered-non-empty guard for
  normal-stage export, explicit unknown-class mapping, gates-presence
  if receipts cross trust boundary). Deployed symmetric (759e3e8c…).
- Neon #10 pooled n=26 anomaly: mechanism CONFIRMED by both reviews
  and the triage bundle (FAIL/SKIPPED excluded from pooled_raw);
  fixed by unconditional pooling in pass #2.
- Independent triage (`reviews/20261218_triage/`): caps are Type-A
  silent-tail (53/53 valid-language), margins flat across steps (no
  monotonic erosion; cap items pre-separated at step 1), manifest
  trails >0.25s in 69–97% of rows. D1-on-SEQDIST validate FAIL stands
  on regime proven harm (not a coverage artifact) per Neon #10 Q3.

Tool status: Experimental. No promotion use beyond candidate +
free-running confirmation; refitted checkpoints never training parents.
