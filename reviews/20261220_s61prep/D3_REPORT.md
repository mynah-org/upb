# D3a/D3b + §62 harvest report (2026-12-21T03:30Z)

Dose extension (§61.4) and enlarged-panel evaluation (§62), both
arms seed 23 unless noted. Promotion remains **HALTED** (EOS gate).

## Dose curves (54-item panel, judged recall; valid points)

| step | D3a (natural) | D3b (PT-context) |
|---|---|---|
| 500 | .167 (AUC .579) | .130 (.547) |
| 1000 | .222 (.663) | .204 (.688) |
| 2000 | .407 (.813) | .370 (.876) |
| 2500 | .500 (.876) | .500 (.913) |
| **3000** | **.556 (.880)** | **.519 (.884)** |

Still rising at 3000 (last-500 gains +.056/+.019); predeclared
plateau falsifier (Δ≤+.02 AND AUC≤.87) NOT met on either arm
(AUC .88/.884). D3a≈D3b on q at matched steps throughout.

## True @3000 endpoints (corrected entries, S62-04 fix)

- D3a@3000: AR pooled .2658 criterion PASS; PT dual PASS (−.0056);
  DE/ES/PV PASS. q Δ +.500 CI95 [+.362,+.633], FA .055.
- D3b@3000: AR pooled .2604 PASS; PT dual PASS (−.0189 — best PT
  retention of the lineage); DE/ES/PV PASS. q Δ +.463
  CI95 [+.328,+.600], FA .055.

## §62 enlarged panel (213 marked, 81 speakers; s62_full.json)

Full panel recall: parent .042 | B3b .343 | **D3a .446** |
**D3b .502** | R1(s11) .343. AUC .893/.922 for D3a/D3b; FA ≤.038.
Gate legs (95% form): D3a Δ+.404 CI-lo +.338 PASS; D3b Δ+.460
CI-lo +.386 PASS; B3b Δ+.300 CI-lo +.226 also passes via delta leg.
Extension-only (159 marked, 71 spk): D3a .434, D3b .497 — gains
NOT driven by the original 54 items. Written stratum consistent.
ʕ retained both arms (Δrec +.025/+.051 vs parent).

Primary comparisons (97.5% simultaneous CIs):
- Dose (D3a−B3b): +.103 [+.023,+.190] — excludes 0. 3000 > 2000.
- Context (D3b−D3a): +.056 [−.004,+.120] — INCONCLUSIVE at Holm
  level (95% CI [+.004,+.111]). Per Neon #17 tie-break the simpler
  D3a recipe is the candidate basis; D3b's PT-retention advantage
  (−.0189 vs −.0056) is recorded for the owner decision.

## EOS trajectory (official diagnose estimand)

PV late: parent .500 → D3A@1000 .474 → @2000 .441 → @3000 .424;
D3B@3000 .421; B3b@2000 .360; R1@2000 .393. PT premature:
parent .174 → .318@1000 → .238@2000 → .280@3000 (D3A);
R1 .250, D3B@3000 .250, B3b .304. All EOS_PATHOLOGY (both kinds).
Clean-EOS promotion gate NOT met; §61.3 stays unfired.

## Judgement

1. Natural dose to 3000 steps is a real, replicated acquisition
   mechanism for q (two seeds at 2000; curve + §62 dose primary).
2. Context-expanded PT replay: no significant q gain; PT
   retention directionally better. Tie-break → D3a recipe.
3. EOS pathology is inherited (PV late) + early training-modulated
   (PT premature from step 1000); dose does not cure either.
   Per §59 branching: q+PT succeed but EOS persists → dedicated
   EOS mechanism track, AR recipe frozen at D3a-3000-natural.
4. Promotion: still HALTED (EOS gate 2; 2-seed @3000 gate 1 —
   seed11 replica queued 2026-12-21T03:21Z; capability matrix and
   spec review outstanding). No §62 condition licenses promotion
   while EOS diagnose is EOS_PATHOLOGY.

Files: d3a3000/d3b3000 corrected readouts (@2000 first-pass files
relabeled in HARVEST_NOTES), probe_tokens/, s62_full.json,
eosdiag_*_receipt.json (R1, D3A1000/2000/3000, D3B3000).
Budget at harvest: 194.5/380 (guard). NOT verified: seed11@3000
replica (running), caps8 on D3 arms, FA cluster CI-up on §62
(CP bound reported instead per preregistration fallback).
