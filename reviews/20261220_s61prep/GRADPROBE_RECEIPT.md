# Q5 gradient probe — receipt (2026-12-20, dgx2)

Entry `SA-E1-DGX2-GRADPROBE3-TRIM25P` (queue INCONCLUSIVE label = the
`result.json` naming defect, fixed in builders since; output artifacts
complete and read directly). Driver `upbn/grad_probe3.py` sha
`c0be1a52…` deployed dgx2; results `gradprobe3_results.json` (this dir).
Parent TRIM25P-S23@500 EMA sha `e22565b7…` ✓ (matches B3b config).
32 draws × batch 8 per task; rows cached ar 381 / pt 194 / pv 362;
always-None params 0 in all tasks; no non-finite draws.

## Verdict (pre-registered rule): ALLOCATION

- `ar_share` (AR mean-grad energy / (AR+PT)) > 0.8 in **31/31 groups**
  (range 0.92–1.00; layer groups 0.96–0.98).
- Interference groups: **none**. cos(AR,PT) of mean gradients is
  near zero in layers 00–16 (−0.03…+0.09), mildly negative in late
  layers 17–23 (−0.05…−0.15) and `out_norm` (−0.34), but everywhere
  inside the same-task noise band (noise_ar 0.16–0.40 ≫ |cos|).
  `out_eos` cos +0.63 with noise_ar 0.93 (EOS head gradients are
  high-variance small-sample; not read).

## Reading (bounded)

At the fork the donor (new-language) gradient energy per batch is
~25× the PT replay gradient energy in essentially every parameter
group, and the directions are near-orthogonal, not opposed. PT
erosion under acquisition is therefore consistent with
**energy swamping + drift**, not destructive interference:
tripling PT replay share (§59 B2, already falsified as a rescue)
raises a ~4% energy share to ~11% — still swamped — which matches
the observed boost-null and the doubled ɐ-drift under boost
(Q5 audit). Per the pre-registered branch, the next discriminating
arm is context-diverse PT replay at matched speech-seconds
(196 rows / 28 speakers today), not share boosting and not
distillation (no interference to distill against).

Limits (recorded pre-data in design + review): deterministic
eval/dropout-0 fork estimand, not the training-time distribution;
mean-energy includes a variance/32 term (share this extreme cannot
flip under that correction); noise band is per-draw-pair scale
(conservative by construction); single fork point (parent), no
trajectory. The 3000-step dose question (§61.4) is the consumer:
if R1 replicates and dose extends, context-expanded replay is the
matched companion arm.

NOT verified: trajectory of cosines/shares during training
(only fork measured); whether context expansion actually rescues
PT at longer dose (that is the next experiment, not this receipt).
