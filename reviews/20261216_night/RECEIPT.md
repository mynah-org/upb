# Night session receipt — 2026-12-16 evening → 2026-12-17 (autonomous, owner-authorised)

Budget: guard reads during the night 135.286 → 136.9 used / 380 cap (entries
declared flat estimates; realised loop time far below). Both GPUs chained
throughout; one operational recovery (dgx queue worker 8h expiry at 23:00 UTC,
relaunched; DE zero-shot path fix requeued). Score entries for ES/DE/FR-style
gens repeatedly BLOCKED on expect mismatch — generations COMPLETE, scoring
completed manually with `preserve_score.sh` (no regeneration), per precedent.

## Thread 1 — EOS/backbone stability (§§30/32 + I2)

- **LRBB03 falsified** (receipt §22): caps 5/7 (gate ≤4), FR cost +0.0299
  both seeds. Scalar backbone-LR line closed.
- **BB-INTERP falsified** (receipt §23): no Pareto knee; FR acquisition is
  backbone-resident (α=1 FR ≈ zero-shot) and collinear with drift. Isotropic
  shrinkage/L2-SP closed. New tool `blend_subset.py` (endpoint-verified).
- **I2 layer-subset** (`night_final_paired.json` on dgx): EARLY graft
  (W2 L0–17) rescues caps (2/4) but destroys FR (+0.20); LATE graft (L18–23)
  does neither (caps 10/15; seam +0.0229 CI>0). Caps-drift and FR both live
  in early/mid backbone → layer-partitioning (T2) pre-falsified per Neon #3.
- **Prosody subagent (CPU, 0 GPU-h)**: late stops are a parent-baseline class
  (W2 8/188; XL 17; B3 shifts to caps 24); EOS-threshold scan at −2/−4/−6
  rescues neither class cleanly (plateau ≈ −5.1). Reports:
  `reviews/20261216_night_prosody/`, `reviews/20261216_night_eos/`.
- Next training pivot (not run tonight): T3 fragment/length-matched donor —
  needs forced alignment for FR slices (no word timings in v3a; M2 measurer
  missing). Recorded blocker, not a silent gap.

## Thread 2 — boundaries/prosody

Executed the audit's ranks #1/#2 on existing generations (above). Findings:
punctuation provably absent from model input in none-mode (collision proof);
typed A1 channel active-not-relocatable (prior); word timings exist only in
source `data_N` (discarded by builders); no consented slow/fast prompt pair
exists on workers. No pause claim made (M1/M2 measurers still missing).
Design for acoustic-boundary arm + measurers: Neon #3 Q2 + night_prosody §N2.

## Thread 3 — cheap acquisition ES/DE (§31)

Pools built CPU on dgx2, deployed symmetric hash-verified to dgx:
ES deduped source `v3a_es_dedup.jsonl` sha `861a0698…` (4,211 unique, 0 conflicts);
`build_dose` R1/R2 + eval100 (prompt-mate manifest `eval_manifest.jsonl`
sha es `0ae8835c…`, de `6b670a80…`); R1 receipts written (MLS CC BY 4.0).
Parent W2 EMA `0eedf70c…`, B3 recipe share 0.25, 500 steps saves 100/250/500,
seeds both, FS0 replay-only controls, stage ANCHOR28. Floors (real speech,
new panels): es 0.109, de 0.109.

| lang | zero-shot PER (caps) | @100 | @250 | @500 | FS0@500 | PV500 retention @500 |
|---|---|---|---|---|---|---|
| DE s11 | 0.226 (12) | 0.109 | 0.086 | 0.079 | 0.205 (9) | macro −0.0078, caps 1 — clean |
| DE s23 | 0.226 (12) | 0.113 | 0.085 | 0.082 | (gen done, unscored) | macro +0.0056 CI-up +0.0236, caps 0 |
| ES s11 | 0.139 (0) | 0.088 | 0.091 | 0.087 | 0.138 | macro +0.0157 CI-up +0.033, caps 4 |
| ES s23 | 0.139 (0) | 0.089 | 0.090 | 0.093 | 0.134 | macro +0.0025, caps 5 |

Paired (jsons `night_final_paired{,3}.json` on dgx):
- DE@500 vs ZS2: −0.146/−0.143 (CI<0); vs FS0 s11 −0.122. Within 0.05 of
  floor: yes (below). **Acquisition gate (PER) passes both seeds.**
- ES@500 vs ZS2: −0.042 (s23); vs FS0 −0.037/−0.050. ES curve flat
  100→500: most gain by 100 steps; FS0 ≈ zero-shot ⇒ donor speech effect
  real but PER-level only; contrast cells (`ɾ|r`, lenition) uncalibrated ⇒
  phoneme claims INCONCLUSIVE per §31.
- Retention: DE/ES PV500 caps (0–5) far below FR-B3@500 (10/13) at these
  doses (R1 1h vs FR R3 3h — dose hypothesis, not isolated). §31 promotion
  gate (macro CI-upper ≤+0.015 both seeds + contrast cell) NOT met ⇒
  **no promotion**; DE@500 s11/s23 checkpoints retained as candidates.
- Cost: train loop ≈0.12 GPU-h/500 steps measured (inventory §4.3);
  whole ES+DE programme ≈4–5 GPU-h realised.

## Not verified

- ç|x (DE) and ɾ|r/lenition (ES) contrast cells: uncalibrated tonight →
  phoneme-level acquisition INCONCLUSIVE (PER-level measured only).
- DE FS0 s23 score (generation complete, manual score not run).
- Late-stop rates on new arms (CPU quantify not run on ES/DE gens).
- No listening performed; no checkpoint promoted; nothing published.

## Next steps (ordered)

1. DE: calibrate ç|x cell CPU (real speech, speaker-disjoint) + score
   DEFS0-S23; decide promotion vs 1000-step extension by §31 gates.
2. ES: calibrate ɾ|r/lenition cells; if ACCESS holds on cells, close ES
   as profile-only (no backbone training needed).
3. T3 fragment-matched FR donor: needs alignment-based slicing (M2 work).
4. TA far acquisition after upstream receipt + W2 baseline + floor.
