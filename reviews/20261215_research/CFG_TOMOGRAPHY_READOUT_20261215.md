# CFG tomography readout (Stage 1) — 2026-12-15

Design: `docs/SUPERVISED_TRACK.md` §23 + Neon investigation
(`NEON_CFG_INVESTIGATION_20261215.md` §3). FX3-500 EMA, seed 11, 28 stratified
French items (8 clean caps / 8 high-deletion caps / 6 stretched / 5 controls /
1 insertion, from the cfg1/cfg2 decomposition). Five passes per item with the
diagnostic runner (`experiments/prosody/cfg_tomography.py`, pinned evaluator
unmodified, R=2 forced for logging): TF (teacher-forced real latents),
C22, C11, C21 (cfg_flow=2, cfg_eos=1), C12 (cfg_flow=1, cfg_eos=2), +8 shadow
frames. Receipts on dgx: `tomography/*.npz` (140), `instrument.json`
(script SHA `3278c1d8…` pre-fix deployed copy — the deployed file includes
the partial-import and teacher-resample fixes, hashes equal on both workers),
analysis `readout-input-r0r5/cfg_tomo_analysis.json`.

## Results (caps per pass / stratum)

| pass | all 28 | clean caps (8) | high-del caps (8) | stretched (6) | controls (5) | insertion (1) |
|---|---:|---:|---:|---:|---:|---:|
| TF (teacher) | 0* | 0 | 0 | 0 | 0 | 0 |
| C22 (2/2) | 0 | 0 | 0 | 0 | 0 | 0 |
| C11 (1/1 logged R=2) | 16 | 7 | 7 | 1 | 0 | 1 |
| C21 (flow2/eos1) | 1 | 1 | 0 | 0 | 0 | 0 |
| C12 (flow1/eos2) | 8 | 1 | 6 | 0 | 0 | 1 |

*TF has no stopping by construction; caps=0 is structural, not a result.
TF at the true phonetic end (teacher-frames index): eos_cond mean **+1.099**,
median +0.22, crossed −1.0 in **64.3%** of items; eos_eos (cfg_eos=2) mean
+2.635; Δeos mean +1.535.

## Decision-matrix reading (Neon §3, hybrid row)

- **Direct contrastive EOS is real but not load-bearing on guided
  trajectories:** C21 (EOS guidance removed, flow still guided) caps only
  1/28 — on clean cfg=2 latents the conditional EOS logit crosses by itself,
  consistent with TF (cond crosses at true end in 64% of items with mean
  +1.1 even teacher-forced). Removing EOS guidance does **not** recreate
  the cfg=1 collapse.
- **Indirect trajectory drift dominates the hard cases:** C12 (EOS guidance
  restored, flow unguided) rescues clean-ending caps (7/8 → 1/8) but not
  high-deletion caps (6/8 remain) — on drifted trajectories the conditional
  EOS signal never forms, so amplifying its contrast cannot stop them.
  This is the hybrid pattern (direct boost for clean endings + indirect
  drift/truncation for the rest), not either pure mechanism.
- **M-A (miss-once attractor) remains open** for the clean-cap subset:
  C12 rescue shows the end signal exists on cfg=1 trajectories for those
  items; whether eos_cond peaks narrowly then decays needs the shadow-frame
  traces (logged, analysis pending as Stage-2 prep).
- **Answer to the efficiency question:** any cfg_flow≠1 or cfg_eos≠1 keeps
  R=2 (measured fact from the loop); C21-style decoupling saves nothing per
  step. The only R=1 saving path (cfg=1 both) is the broken operating point.

## Gate to Stage 2 (§23)

Stage-1 acceptance met (parity probe served coupled by construction —
evaluator contract PASS inside the run; affine identity by construction in
`eos_decompose` and unit-tested; 140/140 npz written). Stage-2 arms proceed
in the order: coupled cfg 1.35 / 1.6 (Pareto frontier, zero code change),
FX3-4k @ cfg=1.5 falsifier for the shared-axis hypothesis, then decoupled
arms only if the coupled frontier leaves a gap they can answer. No serving
or threshold change is authorised by this readout.
