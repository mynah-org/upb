# B3b EOS completion — diagnose + caps8 + CPU transitions (2026-12-20)

Official diagnose (`eosdiag_b3_receipt.json`, this dir): verdict
**EOS_PATHOLOGY** (kind both), recommendation PROCEED-TO-REPAIR.
Checkpoint `43a46714…` verified before use; dumps PV11/PT11 from the
§60 B3EOS chain (12/12 PASS).

## Per-regime rates (official estimand; late / premature / never)

| arm | PV11 late | PV11 prem | PT11 late | PT11 prem |
|---|---|---|---|---|
| PAR | .500 | .071 | .174 | .174 |
| A1 | .441 | .068 | .120 | .280 |
| A2 | .460 | .060 | .150 | .100 |
| **B3b** | **.360** | .060 | .130 | **.304** |

Caps 8-seed (valid-only, `caps8_count.py`): B3b pooled80 **19/840 =
2.26%** (per-seed spikes recur: seed-61 cell 6/60) vs A1 26/480
(5.4%), A2 18/480 (3.8%) Stage-1.

## Reading

- PV late-stop: B3b is the lowest of the four arms (36.0%) but
  remains parent-class in kind — inherited pathology, partially
  modulated by training (CPU transitions PAR→B3b, all-items join:
  late→late persistence 24/36 = 67%, 11 late→good repairs, most of
  any arm). No bias shift cures it (sweep extension: min PV late
  28% at shift −4 bought with 39% never).
- PT premature-stop: B3b is the worst arm (30.4%, 7/23 judged;
  parent .174, A1 .280, A2 .100). CPU: parent PT-early items persist
  4/5 under B3b; 2 good→early new. Q3-3 pattern holds for B3b
  (PT early items slow: 7.1 ph/s vs good 11.8; PV late fast:
  15.9 vs 14.2). PT boundary behavior remains the
  training-modulated, dose-sensitive component — note 2000-step
  natural dose (B3b) vs 500-step boosted (A2 .100): longer exposure
  correlates with more PT premature here, opposite to its PT PER
  improvement. One seed each; do not over-read.

## §61.3 condition evaluation

Pre-registered condition: target-end-truth arm fires only if B3b PV
late ≥40% (parent class). Measured 36.0% → **condition not met;
§61.3 arm does not fire.** The dominant B3b EOS defect is PT
premature (30.4%), which trailing-target trimming does not address
mechanistically (slow-speech duration-prior reading, Q3-3). EOS
repair remains available experimentallly (diagnose-first,
fail-closed) but is not mandatory per acquisition (§59 stance
retained).

Limits: PT11 judged n=23 (labelled share .333 < .35 floor — the
diagnose itself flags it); single seed; CPU estimand differs from
receipt estimand as documented in EOS_CPU.md.
