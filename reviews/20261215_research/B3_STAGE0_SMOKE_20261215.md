# B3 Stage-0 (CTRL@2k baseline) + smoke preflight — 2026-12-15

Design: `docs/SUPERVISED_TRACK.md` §25 as amended per Neon PASS-WITH-FIXES
(`reviews/20261215_infra/NEON_B3_RECONCILIATION_20261215.md`).

**Stage-0 results (dgx, all PASS; receipts in `exp/nc1/B1CTRL11-2000-*` +
`readout-input-r0r5/splitloss_ctrl2000.json`):**
- CTRL-11@2000 FR EMA corpus PER **0.1053** (clean vs 500's 0.1031);
  FR RAW **0.1195** (already +0.015 vs RAW@500 0.1049 — RAW degrades
  before EMA, the lag Neon F3 cites).
- Split-loss CTRL@2000: train flow 0.2452, dev flow 0.2968 →
  `RETENTION_PRESERVED_ACQUISITION` (vs CTRL@100 baseline; memorisation
  pattern not yet present at 11.1 passes in teacher-forced loss).
- PV@2000 EMA recognition complete (full paired retention readout is
  computed at D3 time with `retention_curves.py`, not here).

**Smoke preflight (F6):** `SA-B3-DGX-SMOKE` PASS (6 steps). Smoke config
(`exp/nc1/_smoke/B3DONOR25-SMOKE.20261215T203529Z/train/config.json`):
`donor_share=0.25`, `donor_rows_per_step=2`, `replay_rows_per_step=6`;
option diff vs CTRL-11 config = **empty** excluding smoke bounds
(steps/max-rows/eval/warmup). Launch therefore queued: `SA-B3-DGX-TRAIN`
(CTRL-11 clone, `--donor-share 0.25`) + FR EMA 500/1000/4000, FR RAW 4000,
PV EMA 500/4000 GEN+SCORE, split-loss B3@{100,500,1000,4000}
(`B3_ENTRIES_20261215.json`). Guard at queueing: COMPLETE, 124.578 used /
252.022 remaining after 3.4 stage estimate (380 ceiling).

D3 reading will classify B3@4k against this Stage-0 cell: mirroring a
clean CTRL@2k = dose-delay (no seed-23); beating it = genuine
stabilisation; both failing = 11 passes already fails.
