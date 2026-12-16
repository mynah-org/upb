# Neon consultation #2 reconciliation (2026-12-16)

Prompt `PROMPT_NEON2_20261216.md` (47,888 bytes; first agy call 404 NOT_FOUND,
retry rc=0, 28,592 bytes; END OF INPUT sentinel absent in bundle — Neon proceeded
and flagged it). Raw: `NEON_RAW2_20261216.txt`.

## Q1 Lead B — L23 TAUTOLOGY CAUGHT (our §16 corrected)

- CONFIRMED ERROR IN OUR READING: L6–L23 bit-exactness is forced by L23
  (bit-exact alone, §4 plumbing). §16/FINDINGS corrected same day; distributed
  re-injection now rests only on the single-layer gradient. Adopted Rank-1:
  L23-excluded range sweep (L0–18, L6–18, L6–22, L18–22, L22 control) —
  QUEUED dgx2 2026-12-16. Rank-2 target-token/Δ̄ prefix patching adopted as
  design follow-up (whole-encoder_output swap same-checkpoint is likewise a
  plumbing identity — stated). Rank-3 prefix-KV band patching; Rank-4
  cross-checkpoint grafts deferred (seam-dominated at n=15, residuals 0.7–0.94).

## Q2 PV4000 — end-anchored rollout demoted

- ADOPTED: end-anchored Δ rollout clamps away the interior where PV4000
  errors live; keep tool (built, smoke queued) for EOS-horizon questions
  (PV500), not as PV4000 primary. Adopted order: (1) CFG scan {1.0,1.5,2,2.5}
  on B3@4000/@2000 (§28 falsifier-adjacent, cheap) + @4000 module grafts
  (cpe / transformer / flow_net+out_norm, with CTRL@2k seam controls —
  encoder seam control also closes our §1 gap); (2) cursor kinematics +
  error-span-stratified Lp + τ-stratified TF (CPU/captures); (3) periodic
  K-frame GT-reset rollout only after 0-step parity verification.
  B3@2000 added as control for the 2k→4k transition in future audits.

## Q3 Boundary/prosody — inference-only first

- ADOPTED: Step-0 CPU audit (pre-boundary lengthening, pause distributions,
  EOS traces at internal clause boundaries, stretch-vs-clause-count
  stratification) + boundary perturbation/masking panel (≤0.2 GPU-h) BEFORE
  any training. Falsifier adopted verbatim. If a gap is measured: typed
  boundary feature bits in existing cpe lanes (Rank 2), training-only
  progression head (Rank 3). CPU audit subagent launched 2026-12-16.

## Q4 EOS variance — anchor multi-seed STOPPED

- ADOPTED: no multi-seed §28 training. Stage-0 zero-training checks queued
  as readouts (generation-seed sweep on existing checkpoints; ANCHOR_s23 GT
  cross-audit for the falsifier record; RAW-vs-EMA caps). Pivot hypotheses:
  step-0 conditioning shock (→ Q5 warmstart), speaking-rate stretch.

## Q5 Track S — FR-WARM-CPE@500 adopted as §29

- ADOPTED in full: French only gate-ready language (Tamil/Kabyle gated
  training stopped). Two-phase arm (cpe-only 150 → joint 350) on s11+s23 with
  zero-cost B3@500 controls; dual payoff via ckpt150 (lightweight profile)
  and ckpt500 (cap stabilization); gates (i) caps ≤4 both seeds + PV macro,
  (ii) FR PER + 3× nasalisation D1 probes, (iii) leakage guard. Stop list
  adopted (no 4000-step runs until Q2 localizes; no §28 tuning; no
  single-seed claims; no L23-inclusive range citations; no discrete TF
  labels on generated trajectories).

## Deviations

- Prefix-rollout smoke proceeds despite Q2 demotion: it tests EOS-horizon
  mechanics for PV500 caps (its designed F4 scope), with null sanity at Δ=1
  as the parity check Neon asked for. PV4000 interior uses the Q2 order.
- Missing END sentinel: bundle construction error on our side (file 3 ended
  at §28 last bullet); Neon answered on complete files. Noted for future bundles.
