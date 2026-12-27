# KAVEL-V1 preregistration — prospective blind velar ka panel (draft for LAN)

Status: PREREGISTRATION DRAFT (Mac-only). No generation authorized until
Stage-0 preconditions below are met and the panel manifest SHA is committed.
Design basis: Neon Q1 (`reviews/20261226_night/neon_nextcycle/RECONCILIATION.md`
§Adopted Q1), KABIG outcome (PLAN §13.36): lab ejective acquisition CONFIRMED
(FS0→D500 Δ+0.271 CI [0.143, 0.400]; FS0→D1000 +0.427 [0.292, 0.552], all legs
PASS); vel INCONCLUSIVE-power (39 selected tokens, 3 clusters, coverage <
Manski decisiveness); conjunctive lab+vel gate FAIL recorded (power failure,
not capability evidence). Frontier (B1) training remains HELD.

## Stage-0 preconditions (0 GPU-h, before panel freeze)

1. **KABIG dump audit** (worker, cpu.sh): per-cluster velar deltas,
   σ_c and ICC ρ measurement, explanation of 13 tokens/cluster
   (30 sentences × 3 seeds = 90 candidates → 39 selected: coverage loss
   breakdown by cause). Output updates the panel sizing below; if
   ρ > 0.3, unique-sentence count rises to 150.
2. **Checkpoint identity**: parent/donor checkpoint paths + SHA-256 recorded
   in an amendment to this file (FS0 control = D3A3000-era parent;
   D500/D1000 = ka-acquired checkpoints of the KAEJ2AR2 lineage used by
   KABIG — exact run names from worker registry, verified, not assumed).
3. **Pool audit**: source sentence pool for velar ka items (same pool family
   as KABIG vel panel) inventoried locally on worker; licence/route status
   recorded per item.

## Panel

- **110–130 unique velar sentences** (target 120), KABIG-disjoint at
  sentence level (no normalized-text overlap with the KABIG vel panel),
  velar-ejective contrast-bearing (same selection rule as KABIG vel cell,
  applied blind to outcomes).
- Frozen by SHA-256 manifest committed to the repo BEFORE any generation.
  Manifest records: sentence id, text, IPA + route, source pool id,
  selection-rule version.
- Generation: 3 fixed generation seeds × 120 sentences per checkpoint arm.
- Arms (no new training): FS0 control, D500, D1000 (identities per Stage-0.2).
  Lab control cell: KABIG lab panel reused as-is (known PASS) for the
  conjunctive gate; no new lab generation.

## Readout and gates (frozen here)

- Existing calibrated ka probe cells (lab/vel; thresholds from the frozen
  probe calibration, unchanged). Cluster bootstrap by sentence (10 000 reps),
  Manski missing-sample bounds, paired FS0-relative deltas per arm.
- **Decisiveness preconditions:** coverage ≥ 0.74 (Neon derivation for
  Manski decisiveness at δ≈0.35); ≥ 100 sentence clusters with selected
  tokens; Δ CI halfwidth ≤ 0.15.
- **Primary endpoint:** velar Δrecall D500−FS0 and D1000−FS0 with twin-FA
  legs as in KABIG (all legs must PASS for a capability claim).
- **Conjunctive gate (retained):** lab PASS (known) AND vel decisive.
  Outcomes: vel PASS → velar acquisition confirmed at panel scope;
  frontier eligibility decision returns to owner (training still needs
  its own preregistration). Vel decisive FAIL → capability absent at
  D500/D1000 dose (panel artefact excluded by preconditions).
  Preconditions unmet → INCONCLUSIVE-power recorded, panel resized once
  with new SHA (no gate weakening).

## Cost and failure interpretation

- Generation: ~360 items × 3 arms ≈ 0.3–0.6 GPU-h (KABIG precedent);
  readout CPU-only. No training.
- Failure modes: coverage < 0.74 → selection-rule audit before any
  re-panel; ρ underestimated → Stage-0 sizing wrong, resize; probe
  recalibration need → STOP (no recalibration inside this preregistration).

## NOT verified

Checkpoint identities (Stage-0.2), pool licence/route per item,
σ_c/ρ values (Stage-0.1), worker readout entry hashes. This draft does
not authorize generation.
