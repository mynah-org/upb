# Budget reconciliation (2026-12-20T20:52Z) — 184.4/380 GPU-h

Owner steer: handoff (OpenCode) reported 175.29/380; migration-night
recap reported 116.3/380. Both were guard reads with different
perimeters. Reconstructed from the queue-time guard itself
(`standalone/budget.py` → `experiments/r9/v3/budget_guard.py`):

## Perimeter (authoritative)

Queue-time guard counts, with prefixes **R10,SA**: local merged
(campaign lane `UPB_CAMPAIGN_QUEUE` + local standalone), peer campaign
snapshot (`UPB_PEER_CAMPAIGN_SNAPSHOT` + `snapshot_at.txt` beside it;
stale age >20 min charged once, capped 48 h), peer standalone fetched
live by ssh. Plus flat peer margin 0.5 h from the ceiling file.
Ceiling file `budget_ceiling.json` sha `529ab40b…` identical on both
workers: **380.0 h** (owner 2026-12-15: +200 over the 180 soft
checkpoint; takeover anchor 116.79 h used then, fully preserved).

## Decomposition (entry-wall hours, fresh merged reads 2026-12-20)

| lane | dgx | dgx2 | total |
|---|---|---|---|
| campaign R10 | 36.750 (299 counted of 353 entries) | 31.410 (142) | 68.160 |
| standalone SA- | 65.130 | 51.138 | 116.268 |
| **worker total** | **101.880** | **82.548** | **184.428** |

Cross-check end-to-end from dgx (`guards.sh upb_guard_budget`, exit 0):
used_h **184.928** = 101.88 + 31.41 + 51.138 + 0.5 peer margin,
status COMPLETE, no stale charge after refresh (below).

## Explaining the two earlier numbers

- **116.3 (night recap):** SA standalone only (prefix `SA-`, local
  queues) — omitted both R10 campaign lanes (68.160 h). Perimeter
  error in the recap, now corrected in STATE/PLAN/FINDINGS.
- **175.29 (OpenCode handoff, 2026-12-19 evening):** same R10+SA
  perimeter. 184.428 − 175.29 = 9.14 h ≈ night entry-wall spend
  2026-12-19 evening → 2026-12-20 04:35Z (§58 tail + §59 B1/B2/B3b +
  Stage-1). Consistent; the exact snapshot-age margin charged at that
  hour is not reconstructable (keeper refreshes since overwritten).
- Takeover anchor check: 116.79 (2026-12-15) = campaign 68.160
  (frozen 2026-12-12, all pre-takeover) + SA 48.63 at takeover;
  SA since takeover = 116.268 − 48.63 = 67.64 h. Coherent.

## Snapshot hygiene (defect found and closed)

At reconciliation, peer campaign snapshots were 16–18 h stale
(snapshot_at ages), which would charge ~16–18 h phantom margin at
queue time. Refreshed both directions hash-verified via the
management Mac (dgx1r9x sha `cf834478…`, dgx2r9z sha `13cd6c64…`,
snapshot_at.txt rewritten both workers). Keeper refresh cadence for
campaign snapshots should be verified next window (standalone peer is
fetched live and unaffected).

## Remaining authorised envelope

380 − 184.43 = **195.6 GPU-h** entry-wall (194.6 net of the 0.5 h
peer margin as the guard reads it). No counters were reset; no guard
parameters changed by this reconciliation.
