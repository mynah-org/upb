# §60 harvest report — B3 replication + dose curve + B3b EOS (2026-12-20)

Status: endpoint judged; dose curve completing via R1B (see defect).
Budget: §60 envelope cap 5.0 GPU-h cumulative.

## Arms as run

- **R1 run1 (dgx, seed 11)**: B3 recipe, 2000 steps natural, train COMPLETE
  (queue label INCONCLUSIVE = pass-token defect only). Panels DE/ES/PT/AR/
  PV500/PV47 PASS. Curve GENs: C500 PASS; C1000/C1500 FAILED closed
  (checkpoint never saved — `--save-every` is a step LIST; builder set
  "500" → saves {500, 2000} only. Fail-closed behavior correct; builder
  defect mine, ledger candidate).
- **R1B (dgx, running)**: lean retrain, `--save-every 500,1000,1500,2000`,
  PT@2000 + AR@2000 panels + AR curve 500/1000/1500 (11 entries).
- **B3b EOS completion (dgx2)**: 12/12 PASS; diagnose + caps8 in
  `reviews/20261220_eos_cpu/B3B_EOS.md` (PV late .360 lowest of arms,
  PT premature .304 worst, caps 19/840 = 2.26%).

## R1 endpoint (corrected readout v2, `r1_corrected2.json`)

- PT_vs_PARENT dual_gate_Q3 **PASS** (pooled Δ +0.0020, winsor Δ −0.0033).
- DE/ES dual PASS; PV valid-only dual PASS. AR criterion PASS
  (pooled PER 0.2594 vs bound 0.265; B3b 0.2588).

## Probe (frozen Kabyle L12, `probe_work/r1_probe_delta.json`)

| arm | q recall | Δq [CI] | AUC | FA [CI-up] | ʕ recall | Δʕ [CI-lo] |
|---|---|---|---|---|---|---|
| parent | .056 | — | .485 | .036 | .892 | — |
| B3b s23 | .370 | +.315 [+.154, …] | .873 | .000 [CP .053] | .938 | retained PASS |
| R1 s11 | .352 | +.296 [+.177, +.438] | .852 | .055 [.135] | .969 | +.077 [−.014] |

ʕ retained-form (R1): floor .969 ≥ .85 ✓, Δ ≥ −0.03 ✓, CI-lo −0.014 ≥
−0.08 ✓, AUC .999 ✓, FA 0 ✓ → PASS. q full §59 form FAILs both seeds
on recall-point/CI-lo legs (unchanged); FA legs PASS both seeds
(B3b CI closed this session, `b3_fa_ci.txt`).

## §60 tree judgment (endpoint legs)

Replicate criterion (PT dual PASS AND q recall ≥0.33 AND AUC ≥0.80):
**MET on seed 11** (PT PASS, q .352, AUC .852), consistent with seed 23
(.370/.873). Natural-dose consolidation is real across seeds, not a
single-seed fluctuation. Remaining tree input: curve slope
(500/1000/1500 from R1B + run1 C500) for the §61.4 dose-extension
condition (still rising 1500→2000). Promotion stays halted (§61 five
gates; q form incomplete on both seeds).

## Dose curve (R1B trajectory, `probe_work/r1b_curve_delta.json`)

| steps | q recall | Δq [95% CI] | AUC | q FA | ʕ recall |
|---|---|---|---|---|---|
| 500 | .074 | +.019 [−.074, .130] | .548 | .091 | .938 |
| 1000 | .241 | +.185 [+.064, .315] | .732 | .073 | .923 |
| 1500 | .296 | +.241 [+.086, .411] | .788 | .091 | .923 |
| 2000 | .333 | +.278 [+.132, .440] | .833 | .055 | .969 |

Slope 1500→2000: recall +.037, AUC +.045 — still rising,
decelerating (1000→1500 was +.056). Δ CI-lo rises monotonically;
FA flat (no memorization signature); ʕ retained throughout
(endpoint CI-lo 0.0). §61.4 condition (still rising at 2000) MET;
dose-extension design fires subject to Neon #16 on LR schedule +
PT-context package. Same-seed realization variance: endpoint q
.333 (R1B) vs .352 (run1); C500 identical .074 both trajectories.

## Defects recorded

1. `--save-every` list semantics (builder) — curve points missing;
   R1B recovery running. Ledger candidate.
2. Queue `result.json` naming + missing `pass_statuses` → completed
   entries labelled INCONCLUSIVE (builders fixed; harvest reads
   artifacts directly, §57 precedent).
3. R1B TRAIN preflight exposure-contract warning (no context
   supplied at enqueue; command shape identical to run1 which ran
   under the contract at runtime) — noted, no effect observed.

NOT verified: curve slope (R1B pending); R1B endpoint realization
(same-seed retrain variance); C500 run1 probe point (scorer pending
at write time).
