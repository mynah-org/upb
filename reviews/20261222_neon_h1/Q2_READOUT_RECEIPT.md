# Sec.66 Q2 pause/stretch readout — receipt (append numbers as cells land)

Cells (D3A3000, items_gt Tend_GT clock, tf_eos feb16eab):
pv + pt × {BASE(trim1.0+sil25), FREEZE_FULL, SIL_FULL, FREEZE_TRUNC, DELETE}.
Smoke ptftrunc PASS 2026-12-22T20:52Z (see SMOKE_S66_RECEIPT.md).

Readout: `q2_readout.py` (paired denominators: speech_found,
Tend_GT ≥35, unclipped both arms, stretch_applied; pre-insert identity
exact[0..ins] vs BASE must hold per item or the item is excluded and
counted). Windows censored by run length report None, never False.

## Decision patterns (preregistered sec.66)

- TIMER: FREEZE_TRUNC fires at original clock (median d_orig ≈ 0)
  while FREEZE_FULL/SIL_FULL fire at manip clock (median d_manip ≈ 0,
  d_orig ≈ +25).
- PROGRESS: FREEZE_FULL + SIL_FULL + FREEZE_TRUNC all fire at their
  completion clocks (d_manip ≈ 0 resp. d_orig ≈ 0 for trunc) and
  DELETE shows no manip-window fire.
- RESIDUAL: DELETE fires at d_manip ≈ 0 despite unseen completion
  (survivor read: j_fire censored fraction + fired subset offsets;
  timer prediction for DELETE is fire at sil-k=D, D up to ~44 > fed 25
  silence, so censoring is expected under TIMER).
- SILENCE-CUE: SIL_FULL fires during insert, FREEZE_FULL does not.
- Non-convergent kinds = artifact, no claim.

## Numbers (to fill)

### pv (primary)
| cell | n_primary | fired | median d_orig | median d_manip | fire_during_insert | window_fired/judged | Δlogit k3/k6/k12 vs BASE |
|---|---|---|---|---|---|---|---|
| BASE | | | — | — | — | | |
| FREEZE_FULL | | | | | | | |
| SIL_FULL | | | | | | | |
| FREEZE_TRUNC | | | | | | | |
| DELETE | | | | | | | |

Pre-insert identity divergent items per cell: TBD.

### pt (secondary)
| cell | n_primary | fired | median d_orig | median d_manip | fire_during_insert | window_fired/judged | Δlogit k3/k6/k12 vs BASE |
|---|---|---|---|---|---|---|---|
| BASE | | | | | | | |
| FREEZE_FULL | | | | | | | |
| SIL_FULL | | | | | | | |
| FREEZE_TRUNC | smoke: median d +1.5 (n=100 traces, all rows) | | 0 True / 0 censored | 75/100 | | |
| DELETE | | | | | | | |

## Reading (to fill after numbers)
