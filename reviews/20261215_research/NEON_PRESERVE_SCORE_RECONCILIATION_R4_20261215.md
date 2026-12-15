# Neon preserve-score R4 reconciliation

Date: 2026-12-15

Neon High reviewed the actual updated `preserve_score.sh` and `run.sh` after the CTC snapshot-selection fix.

Verdict: **PASS** for static implementation review.

Confirmed: failure propagation, staged JSON writes, completion-marker/hash reuse, lock handling, argument validation and compatibility with `run.sh`.

Runtime verification still required: both worker SHA checks, the CPU scorer smoke and full queue handoff. The CTC cache was independently inspected: one complete snapshot is available (`2c733782...`); incomplete snapshots are now rejected by the script.

Minor follow-up applied after this review: initialize `pyrc=0` to prevent environment leakage. This is shell hygiene and does not change the reviewed control flow.
