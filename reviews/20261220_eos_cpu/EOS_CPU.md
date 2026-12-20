# EOS CPU analyses — bias Pareto sweep + parent→child transitions (2026-12-20)

Neon #15 Q2/Q3 items 1–2 (CPU, 0 GPU-h). Script `eos_cpu_analyses.py`
(reuses `experiments/r9/next/eos_replay.stop_frame/classify` verbatim,
threshold −1.0, countdown 1); results `eos_cpu_results.json`; data copied
from dgx/dgx2 `staging-step4/eosdiag_s59_*` items + `EOSDUMP-S59-*` traces
into `data/` this session.

## Validation vs §59 diagnose receipts — rates align, denominators differ

This is an independent re-analysis on the same dumps, NOT a reproduction
of the diagnose gates: the receipts' pooled/raw estimand uses
unique-(language,filename) fit denominators (judged 79/84/70), this
script uses all valid labelled items joined to traces (PV judged
83/85/76, PT 32/34/29). PV late at shift 0: PAR 50.6% (receipt-pooled
figure 50.0%), A1 43.5% (44.1%), A2 48.7% (46.0%). Rates agree within
≤2.7pp; exact-count reproduction FAILS by subset definition and is not
claimed. All comparisons below are within-script (same subsets across
arms/shifts), which is what the sweep and transitions need.

## Joint bias sweep — bias cannot cure PV late on these dumps (MEASURED)

PV late rate vs head-bias shift (−2/0/+2/+4), all valid items:

| arm | −2 | 0 | +2 | +4 | PV never @+4 | PV premature @+4 | PT premature @0→+4 |
|---|---|---|---|---|---|---|---|
| PAR | .542 | .506 | .434 | .374 | .000 | .072 | .156→.188 |
| A1 | .400 | .435 | .377 | .282 | .000 | .082 | .235→.235 |
| A2 | .566 | .487 | .395 | .303 | .000 | .053 | .103→.103 |

No shift in [−4,+4] brings PV late ≤2% on any arm (min over grid:
A1 23.5% at −4, bought with 56.5% never). Post-speech EOS logits on
late items sit ≪ threshold−4: the trajectory simply never approaches
the stop region. **Bias-only cure (Neon Q2b) is falsified as a cure on
these dumps** — it is not even effective masking. This strengthens the
dual-origin reading: PV late-stop is a backbone-trajectory property
inherited from the parent (see transitions), not a head-calibration
offset. Source prevention (Q2a target-end-truth on acquisition AND PV
replay targets) remains the primary test; rollout-state head refit
(Q2c) stays diagnostic.

## Paired transitions PAR→child (items valid in both)

PV (n=73→A1, 67→A2): late→late persistence 28/38 (74%) and 26/33 (79%);
late→good repair only 8 and 6 items; good→late newly broken 3 and 4.
The late item set is largely stable across acquisitions → inherited
item-level pathology, modest churn both ways.

PT (n=30→A1, 28→A2): A1 creates 3 good→early (PT premature 15.6%→23.5%
all-items; early items persist 3/3). A2: 1 good→early, 2 early→good,
1 good→never — churn without systematic degradation. PT boundary
behavior is training-modulated at item level (consistent with §58:
A1 PT early-stop 28% vs A2 10% on the diagnose estimand), while PV
late is parent-carried.

## Limits

Trace logits are the dump's rounded values; subsets are the labelled
valid items only (reject rate high: 115/302 PAR items labelled — the
unlabelled majority could behave differently); n per cell is small
(PT judged ≈30/arm → ±9pp binomial noise at 1σ). B3b dumps join this
analysis when the §60 B3EOS chain finishes (PV11 running since
21:00Z 2026-12-20, PT11 + PV47S pending).
