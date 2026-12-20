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

## Addendum Q3-3 — frames-per-phone / speech-rate split (`q33_frames_per_phone.py`)

Ref phones = IPA characters in the eval manifest (digraphs count as
their characters, consistent across arms); rate = ref phones /
last_phone_end_s; classes from the same replay join as above.

- **PV late items are fast**: median rate 15.5–15.9 ph/s vs 13.3–13.9
  for good (frames/phone 0.79 vs 0.94), consistent across PAR/A1/A2,
  and their audio energy ends ≈0.1 s after the last phone
  (non-speech-tail share only 0.27–0.32 vs 0.63–0.70 for good — good
  items are the ones whose head-silenced audio babbles on, while the
  replay rule still stops in-window).
- **Early items are slow**: PV early median rate 3.6–4.0 ph/s
  (frames/phone 3.2–3.5, n=4–7/arm); PT early 8.6–9.0 vs PT good
  11.9 (frames/phone ≈1.4 vs 1.05, n=3–8/arm — weak cells).
- Reading (HYPOTHESIS): the EOS logit behaves substantially like a
  duration prior — fast content ends before the prior fires (late),
  stretched content outlasts it (early). This predicts target-end-truth
  trimming helps mainly by sharpening the content-end boundary in
  training targets, and that rate variation will keep producing
  early/late tails even after a head refit unless the head conditions
  on content progress. Q3-4 (boundary jitter normalized by
  within-parent across-seed jitter) is NOT computed: only seed-11
  dumps exist per checkpoint; PV47S generation seeds have no dumps.

## Addendum Q3-2 — caps variance decomposition, item vs seed (`caps_variance_decomp.py`)

B3b PV panels, balanced grid 60 items × 8 seeds = 480/480 cells,
grand rate 19/480 = 3.96% over the seed panels (PV500/PV47 valid-only
contract as caps8):

- seed rates: s11 .000, s29 .017, s47 .050, s53 .033, s59 .067,
  s61 .100, s67 .050, s71 .000.
- item-effect variance ≈ 0.0091 vs seed-effect ≈ 0.0004 (method of
  moments net of Bernoulli sampling): **item identity dominates
  seed by >20×**. 52/60 items never cap, 8 mixed, 0 always.
- Reading: fresh-seed caps spikes (§59 Stage-1) are item×seed
  residual cells on a few cap-prone items, not systematic seed
  effects — consistent with the §59 retraction of the §58 A2 caps
  PASS as sampling variance at panel level. Caps-rate comparisons
  across arms should use pooled 8-seed rates (as §59/§60 do), not
  single-seed panels.

A1/A2 decompositions NOT recomputed: their PV47S scores were
completed manually (§59, preserve_score.sh) and live in
evaluator-output layouts outside the standard
`<panel>_preserve/recognition.json` contract; §59 caps8 counts
stand as recorded. B3b is the current candidate arm and its grid
is complete.

## Limits

Trace logits are the dump's rounded values; subsets are the labelled
valid items only (reject rate high: 115/302 PAR items labelled — the
unlabelled majority could behave differently); n per cell is small
(PT judged ≈30/arm → ±9pp binomial noise at 1σ). B3b dumps join this
analysis when the §60 B3EOS chain finishes (PV11 running since
21:00Z 2026-12-20, PT11 + PV47S pending).
