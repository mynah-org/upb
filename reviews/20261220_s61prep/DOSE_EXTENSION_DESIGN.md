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

## Arms D3a/D3b (matched pair, seed 23; Neon #16 Q1/Q5 adopted)

Measured B3b schedule correction (Neon #16): warmup 100 + CONSTANT
LR (`lr_min_ratio=1.0`; backbone 1e-5, encoder 2e-4, ema 0.999) —
no cosine decay exists to rescale. Both arms keep the exact recipe
form; only the step horizon changes (fresh from TRIM25P-S23@500,
not warm restart), so D3@2000 intermediates stay LR-matched.

- **D3a dose-only**: 3000 steps, standard B3 replay (196 PT rows),
  save-every 500,1000,1500,2000,2500,3000. QUEUED dgx 2026-12-20.
- **D3b context-expanded**: identical 3000 recipe/schedule, PT
  slice expanded to ≤55 speakers / ≥2× unique rows (pool census:
  1033 files / 55 speaker prefixes — ≥56 impossible, Neon catch),
  PT speech-seconds per step matched to B3b, ZERO speaker/utterance
  overlap with PT eval panels asserted in builder receipt,
  duration/rate distributions matched + IPA provenance receipt
  (step-3 PT pool lineage) before queueing on dgx2.
- Both: panels DE/ES/PT/AR/PV500/PV47 at 3000, AR curve probes
  500/1000/2000/2500/3000, EOS dumps PV11/PT11 at 1000/2000/3000 +
  caps8 at 3000. Comparisons: D3a@3000−B3b@2000 = dose;
  D3b@k−D3a@k = context. Seed 11 replicate only on §62 gate pass.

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
