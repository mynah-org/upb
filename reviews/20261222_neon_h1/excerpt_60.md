## 60. B3 replication + dose curve + B3b EOS completion (PREREGISTERED 2026-12-20)

DIAGNOSTIC_ONLY. Budget reconciled 184.43/380 entry-wall
(`reviews/20261220_budget/`); §60 envelope cap 5.0 GPU-h (expected
~3.8). No promotion decision in this section regardless of outcome.
Gate forms unchanged from §59 declarations (Q3 Type-7, PV valid-only
seed-matched, AR criterion in code, q form, ʕ retained form, loops 0).
Enrichment and replay-share boost lines stay closed (no new
discriminating hypothesis).

**Arm R1 (dgx):** B3 recipe replicated on train seed 11 — parent
TRIM25P-S23, 2000 steps natural donor, standard replay,
**save-every 500** (checkpoint_000500/001000/001500/002000 preserved).
Full panels (DE/ES/PT/AR/PV500/PV47 gens+scores) at ckpt_002000;
AR500 gens+scores at ckpt_000500/001000/001500 (dose curve: AR PER +
probe q/ʕ at 500/1000/1500/2000). Decision: R1 replicates B3b (PT dual
PASS AND q recall ≥0.33 AND AUC ≥0.80) → natural-dose consolidation
real, design §61 dose extension (3000 steps) + second-seed already in
hand; R1 PT dual FAIL or q recall <0.15 → B3b was a seed fluctuation,
close the dose line and document; intermediate (PT PASS, q
0.15–0.33) → dose plateau, stop dose escalation.

**B3b completion (dgx2, ckpt sha `43a46714e6fd160c3c9afa07c383cf157a7f239bf292d199e53b7dd35b161861`):** EOS dumps PV11/PT11 +
diagnose; caps at 5 fresh PV gen-seeds (53/59/61/67/71) with the
expect-glob rename defect fixed in the builder (asserted). Decision
input to §61 only: B3b 8-seed caps rate and PV late-stop reported
against parent/A1/A2 (50.0/44.1/46.0%) — no recipe claim from one seed.

**Defect-class controls (steer §8):** builders assert seed-glob/expect
consistency and checkpoint-step consistency fail-closed; the §59
PV47S expect-glob defect (INCONCLUSIVE gens, manual scores) is the
regression case. Entry-preflight enhancement for seed-glob checks is
deferred to §61 with its own review (trainer-adjacent surface).

**Outcome (2026-12-20, `reviews/20261220_s60/REPORT.md`):** R1 seed-11
endpoint MET the replicate criterion — PT dual PASS (pooled +0.0020),
AR criterion PASS (0.2594 ≈ B3b 0.2588), q recall .352 (Δ +.296,
CI-lo +.177), AUC .852, FA .055; ʕ retained PASS (.969). Two seeds
agree: natural-dose consolidation is real, not seed fluctuation.
q full §59 form still fails recall-point (≥.40) and CI-lo (≥+.20)
legs on both seeds; promotion remains halted. Dose curve:
--save-every is a step LIST (builder defect; run1 saved {500,2000},
curve GENs failed closed) — R1B retrain with the corrected list is
running; curve (R1B): q .074→.241→.296→.333 at 500/1000/1500/2000, AUC
.548→.833, ΔCI-lo monotone rising, FA flat, ʕ stable — still
rising at 2000 (decelerating), §61.4 condition met. B3b EOS
completion: PV late .360 (lowest arm), PT premature .304 (worst),
caps8 19/840 (2.26%) — `reviews/20261220_eos_cpu/B3B_EOS.md`.

