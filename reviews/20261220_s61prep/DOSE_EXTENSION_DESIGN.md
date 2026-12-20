# §61.4 dose extension + PT context expansion — design (2026-12-20)

Status: DESIGN, conditional. Fires only on the §60 replicate branch
(MET at endpoint) AND R1B curve still rising 1500→2000. If the
curve plateaus (flat 1000→2000) or collapses, this design is
closed without queueing (plateau → stop escalation per §60 tree;
collapse → seed-variance forensic first).

## Evidence this design must answer

- Two-seed endpoint agreement at 2000 natural steps (q .352/.370,
  PT dual PASS both, ʕ retained both) — consolidation real.
- Curve so far (run1): 500 steps q .074 (Δ CI includes 0) → 2000
  .352. Slope shape 1000/1500 pending R1B.
- Grad probe (ALLOCATION): donor energy ~25× PT replay per batch,
  orthogonal directions — PT protection at longer dose needs
  either more PT exposure diversity (28 speakers today) or
  consolidation separation, not share boosting (falsified §59).
- B3b PT premature-stop .304 (worst arm) warns longer dose may
  trade PT PER retention against PT boundary behaviour — EOS
  endpoints mandatory in this arm.

## Arm D3 (single package arm, seed 23 first)

- Recipe: B3 exact, **3000 steps** natural AR donor (share 0.25),
  proper LR schedule for 3000 (schedule scaled, not dead-LR
  continuation of the 2000 recipe), save-every 500,1000,1500,2000,3000.
- Replay: standard pool EXCEPT PT slice expanded: PT rows from the
  wider PT pool (target ≥56 speakers, ≥2× unique rows) with PT
  speech-seconds per step matched to B3b (same expected PT seconds
  per 1000 steps; more unique contexts instead of repeats).
  Manifest builder + receipt (speaker/row/second accounting,
  fail-closed asserts) precede queueing; originals untouched.
- Panels at 2000-equivalent and 3000: DE/ES/PT/AR/PV500/PV47 +
  AR curve probes at 2000/2500/3000; EOS dumps PV11/PT11 at 3000
  + caps8. Seed 11 replicate only if seed 23 signals.

## Decision inputs (no promotion in D3)

- q form legs + PT dual + EOS (PV late, PT premature) + caps8 at
  3000 vs B3b/R1 endpoints. Dose-response read across
  500/1000/1500/2000/3000 within seed 23 trajectory checkpoints.
- If 3000 improves q without PT/EOS regression → §62 candidate
  design (still needs §61 five gates incl. 2-seed + capability
  matrix). If PT premature worsens further → dose/context trade
  is the finding; consolidation-branch design (Neon Q5 item 2)
  becomes the successor, not more dose.

## Cost

~2.2 GPU-h (train 3000 ~1.5h + panels/dumps ~0.7h) within §61
envelope (6.0 GPU-h cap; falsifier+probe already spent ~0.7h).

Pool census (dgx, 2026-12-20): recipe_eu PT audio holds 1033 files
across 55 speaker prefixes vs the replay slice's 196 rows / 28
speakers — ≥2× expansion at matched seconds is feasible; builder
must still produce IPA rows + hashes from the step-3 PT pool
provenance (receipt will state exact source manifest).

NOT verified: curve slope (R1B);
LR schedule scaling choice (to be fixed in preregistration text
before queueing, with Neon #16 consult).
