# Neon High reconciliation — next-cycle design review (2026-12-26 night)

Run: `gemini-4-neon-high`, `--effort high --mode plan`, bundle
[BUNDLE.md](BUNDLE.md) 36,420 bytes / 4 files (limit 150,000 OK), first
attempt exit 0, marker confirmed in first line. Raw: [NEON_RAW.txt](NEON_RAW.txt).
Runner draft: [RECONCILIATION_DRAFT.md](RECONCILIATION_DRAFT.md). This file is
the coordinator's adopted reconciliation (Ember, 2026-12-26 night). Neon gives
independent diagnosis, not approval; nothing here authorizes training,
promotion or publication.

## Coordinator resolutions of draft NOT-verified items

1. **SEQDEESR(r7) ES PER 0.0932 — CONFIRMED by coordinator measurement.**
   Read tonight from `SEQDEESR-S11E500-EMA_preserve/recognition.json` on dgx1
   (aggregator plast_readout_table.py): ES 0.0932 [0.088,0.105] hitmax 0.01;
   DE 0.1186 [0.110,0.132] hitmax 0.05.
2. **PLAST freeze masks — CONFIRMED from queue commands read tonight:**
   L1 `--scope encoder`; L3 `--scope selective --selective-layers 0,13-23`;
   L4 `--scope joint`; all `--parent-weights ema`, 500 steps, donor es R1,
   parent DEACQ-S{11,23} checkpoint_000500.
3. **Measurer legs AR2/D500 — CONFIRMED from tonight's bootstrap verdicts:**
   FS0->AR2 and FS0->D500 both PASS fa_rtasp/fa_tts/auc legs on lab and vel
   (verdict JSONs staging-ka1/bootstrap_fs0_vs_ar2.json,
   bootstrap_fs0_vs_d500.json, read by coordinator 2026-12-26).
4. **Tamil RT FA numerics / place-identity — PARTIALLY RESOLVED.**
   probe_codec_v1.json codec gates are booleans per leg (all True for
   stop_voiceless h8/h12/h16); exact FA values are in fa_by_class and will be
   quoted at readout. JOINT_CALIBRATED verdict implies gates_real
   place_identity True (gate_verdict returns MARKING_LEVEL otherwise).
   **Permutation null (stit.contrast.validate) NOT run — remains owed.**
   Fail-closed adoption: Tamil GEN stop-cell results are capped at
   marking-level wording until the permutation-null receipt exists.
5. Q1 power inputs (sigma_w/rho), all Neon GPU-h estimates, Q2 paired-CI
   half-width assumptions, step-size confounder, 13-tokens/cluster
   replication hypothesis: **remain NOT-verified hypotheses** (0-GPU-h checks
   proposed by Neon, scheduled as next-cycle CPU work, not run tonight).

## Adopted decisions

- **Q1 (velar panel):** HOLD frontier training — consistent with tonight's
  gate outcome (vel INCONCLUSIVE-power, conjunctive lab+vel FAIL recorded,
  lab drop confirmed). Next cycle: 0-GPU-h KABIG dump audit (per-cluster
  deltas, sigma_c/rho measurement, 13 tok/cluster explanation), then a
  prospective blind KAVEL-V1 panel (KABIG-disjoint, ~110-130 unique vel
  sentences, panel frozen by SHA before generation) keeping conjunctive
  lab+vel. Coverage ≥0.74 needed for Manski decisiveness at delta~0.35
  (Neon derivation, accepted as design constraint).
- **Q2 (PLAST):** primary claims restricted to r9 arm-vs-arm and
  parent-relative; SEQDEESR (r7) is historical context only. L3 adoption
  criteria (coordinator-adopted from Neon proposal): ES noninferiority
  margin +0.015 AND DE superiority (point ≤ −0.015 with paired CI-hi < 0)
  in both seeds, hitmax as hard veto (≤0.03 and not ≥ L4+0.03), within-seed
  pairing only. Step-size confounder check (loss trajectories / layerwise
  drift, 0 GPU-h) owed before any "selective freezing" claim.
- **Q3 (Tamil):** proceed fail-closed. Before interpreting generated-audio
  probes: quote RT FA numerics + place-identity from probe_codec_v1.json,
  run permutation null (above). Layer h8 frozen as primary
  (selected_layer_on_dev). Save interpretation order 500→250→100
  (100-only PASS = INCONCLUSIVE non-monotonic). Paired delta vs FS0
  mandatory (in-hull retroflex confound). Approximant stays
  MARKING_LEVEL_MAX; lateral INCONCLUSIVE measurer-blocked; calibrated-cell
  FAIL on generated audio defaults INCONCLUSIVE pending domain-gap triage.

## Not verified by this review

Everything in draft items 4-7 above; PLAST DE/L1/S23 readouts (pending in
chain at review time); Tamil screen outcomes (queued, not run); KAVEL-V1
panel feasibility/cost; permutation null; step-size confounder.
