# M0 pilot pre-registration — guided-EOS (D3) vs plain EOS controls (2026-12-28)

Written before any pilot result. Parent for all arms: D3A3000
(`SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt`, EMA weights), 500 steps,
seed 23, batch 8, donor_share 0.25, `flow_batch_multiplier` 4, lr constant
(backbone 1e-5, encoder 2e-4), anchors identical in all arms
(`anchor_vel_weight=1.0`, `anchor_eos_weight=0.01`, `anchor_z_weight=0`),
manifests and replay/donor composition identical to the D3A recipe.
The ONLY difference between arms is EOS supervision.

| Arm | eos_weight | guided_eos_weight | guided_cfg |
|-----|-----------|-------------------|------------|
| C0  | 0.1       | 0 (off)           | —          |
| C2  | 0.2       | 0 (off)           | —          |
| D3  | 0.0       | 0.1               | 2.0        |

C2 is the gradient-scale tie-breaker: at cfg=2 the guided term applies
twice the conditional-logit gradient of C0, so D3 beating C0 alone cannot
attribute the effect to the guided formulation.

## Primary endpoint (permanent EOS battery, EMA weights, cfg=2, thr=-1.0,
## countdown=1, seed 11; paired by item against C0)

- Rate of excessive terminal silence: fraction of items with terminal
  silence > 2 s (secondary: > 5 s, > 10 s, frame-cap rate; distributions
  p50/p90/p95/max reported in full).
- Success: D3 reduces the >2 s rate vs C0 with a paired 95% bootstrap CI
  excluding 0, AND beats or matches C2 on the same endpoint.

## Guardrails (any breach rejects D3 regardless of the primary endpoint)

- Premature-stop or terminal-omission rate increase vs C0 by > +2 pp
  (paired CI strictly > 0).
- Repetition or babble rate increase; ASR intelligibility regression on the
  battery panel; flow dev loss regression beyond run-to-run noise.
- `eos_null` telemetry inversion (null BCE rising while guided falls) —
  triggers the null-drift investigation, not silent acceptance.

## Operating-point check

Post-hoc threshold sweep on the C0 factorial captures: if a free threshold
shift of C0 dominates D3 on the (tail-silence vs premature-stop) frontier,
the guided objective is unnecessary (recorded as NEGATIVE for the
mechanism, whatever the pilot endpoint says).

## Interpretation rules

- D3 > C0 and D3 > C2, guardrails clean → guided supervision supported;
  proceed to M1 design on the D3 arm.
- D3 ≈ C2 > C0 → plain EOS weight explains the gain; guided formulation
  falsified as unnecessary complexity (VALID NEGATIVE for D3 at cfg=2).
- No arm improves → EOS weight/logit-formulation axis is not the binding
  constraint at 500 steps; next mechanism must attack free-running state
  distribution (M1), not more weight tuning.
- Wide CIs including both 0 and meaningful gains → INCONCLUSIVE, enlarge
  panel before any follow-up training.

Cost estimate: ~0.25 GPU-h per plain arm, ~0.35 GPU-h D3 (extra backbone
pass), plus one battery generation per arm (~0.3 GPU-h each). Total
≈ 1.6 GPU-h against 148.7 GPU-h remaining of the 380 ceiling.
