# Sec.66 Q2 pause/stretch — final readout receipt (2026-12-22 night)

Cells on dgx1, D3A3000, Tend_GT clock (items_gt, STIT speech_bounds on
GT audio), tf_eos feb16eab (all cells) except pvftrunc2 2f2fcdaf
(tail-refusal fix; freeze-trunc short items only). Raw: q2_pv.json,
q2_pt.json (this dir, readout_a2-independent `q2_readout.py`).
Pre-insert identity exact[0..ins] vs BASE: **0 divergent items in every
cell** (pv 200/200 freeze/silence/delete, 104/104 freeze-trunc applied;
pt 100/100 all cells). Manipulations are therefore causally clean at
the prefix by construction check.

## pv panel (primary; BASE n=159 primary, manipulations n=159 except freeze-trunc n=104 applied)

| cell | median d_orig | median d_manip | fire during insert | window fired | median Δlogit k3/k6/k12 vs BASE |
|---|---|---|---|---|---|
| BASE | — | — | — | 143/159 | — |
| FREEZE_FULL | +25.0 | 0.0 | 5 | 147/159 | +0.26/+0.12/+0.12 |
| SIL_FULL | +25 | 0 | 5 | 138/159 | +0.33/+0.66/+0.65 |
| FREEZE_TRUNC | 0 | 0 | 2 | 77/104 | −1.96/−1.07/−0.20 |
| DELETE | −10.0 | +2.0 | 0 | 97/159 | −1.94/−0.73/−0.27 |

## pt panel (secondary; n=100 all cells)

| cell | median d_orig | median d_manip | fire during insert | window fired | median Δlogit k3/k6/k12 vs BASE |
|---|---|---|---|---|---|
| BASE | — | — | — | 96/100 | — |
| FREEZE_FULL | +25.0 | 0.0 | 0 | 99/100 | +0.61/−0.17/+0.20 |
| SIL_FULL | +25.0 | 0.0 | 1 | 98/100 | +0.76/+0.39/+0.53 |
| FREEZE_TRUNC | +1.5 | +1.5 | 0 | 75/100 | −1.95/−2.64/−1.05 |
| DELETE | +23.0 | +58.5 | 0 | 22/100 | −10.70/−5.96/−2.93 |

## Reading against the preregistered patterns (sec.66)

- **Insertions shift the firing clock by exactly K on both panels**
  (d_orig median +25 = K, d_manip ≈ 0). Consistent with both an
  elapsed/remaining timer and progress-tracking-with-pause; not
  discriminating alone.
- **FREEZE_TRUNC fires at the ORIGINAL clock** (pv median d_orig 0,
  pt +1.5) — the TIMER signature for first-crossing — **but with
  strongly depressed EOS logits vs BASE at that clock** (Δk3 ≈ −2.0
  both panels; pt Δk6 −2.64). A pure open-loop timer predicts
  BASE-like logits at original Tend; the model instead registers the
  missing/truncated content. Pure TIMER (i) is rejected as the whole
  mechanism.
- **DELETE is panel-divergent**: pv fires at the remaining-content
  clock (d_manip +2; RESIDUAL/PROGRESS-like), pt does not (d_manip
  +58.5, window 22/100, Δk3 −10.7). The delete operationalisation is
  the weakest discriminator (deletion size D scales with Tend:
  pv D≈13 < fed silence 25 vs pt D≈36 > 25, so the pt timer
  prediction is silence-starved by construction); per sec.66,
  non-convergent kinds admit no claim from DELETE alone.
- **No SILENCE-CUE separation**: during-insert fires are rare and
  disjoint by item (pv silence-only 8 / freeze-only 7 / both 0 on the
  full panel; pt 1 silence-only), i.e. threshold-proximity noise, not
  an acoustic-silence trigger.

**Synthesis**: the EOS response is a completion-contingent signal
with an elapsed-time component: pauses delay firing by exactly their
length (timer-like), yet truncated/deleted content depresses the EOS
logit at the would-be completion clock (progress/residual-sensitive).
Neither pure open-loop timer (i) nor pure content-progress (ii)/(iii)
fits all cells; the preregistered patterns resolve to a mixed
mechanism. H8-lite remains excluded (closed-loop tracking is not
falsified — sec.64c reopening trigger not met).

## Incidents (recorded, artifacts preserved on worker)

- pvftrunc first attempt FAILED on item 1 (tail<=K plain-ValueError
  crash). Fix: StretchTailRefusal -> BASE-fed unapplied item
  (reviewed, deployed 2f2fcdaf). Retry pvftrunc2 COMPLETE:
  104 stretched / 96 tail-refused — the pv freeze-trunc estimand is
  therefore the Tend>~4 s subpopulation only.
- All other cells COMPLETE first try; receipts in worker
  `exp/nc1/TFEOS-S66/D3A3000/<cell>/tf/`.
