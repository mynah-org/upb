# Neon H1/Q2/Track-C consultation — coordinator reconciliation (2026-12-22 night)

Source: `ANSWER_raw.txt` (agy, gemini-4-neon-high, --effort high,
--mode plan; marker + 9 files confirmed; bundle 60,895 bytes).
Verdict: PROCEED conditional on Phase-0 CPU checks. Neon is advisory
only — it does not replace gates, reviews, or the owner GO already
given for tonight's window (dgx1 only; dgx2 reserved, read-only).

## Classification of material Neon claims

CONFIRMED (against inlined receipts / track records):
- TF v3 numbers, clipped overshoot 3–81 frames, H1 pool asymmetry
  (replay trail p90 1.0s vs donor 0.15s), eos_loss audit conclusion.
- Estimand mismatch ruled out for A3 (pooled C1 = −0.147 in the
  receipt — worse than the per-pair median +0.212).
- B3b anti-correlation (lowest PV late 0.360, worst PT premature
  0.304) — in §62 record; adopted as a design risk for H1 (bias
  tradeoff branch in the decision rule).
- H8-lite correctly excluded under the locked §64c A1 branch;
  reopening triggers (Q2 falsifies closed-loop, or clean H1 negative)
  adopted as the preregistered conditions.

ALREADY KNOWN / already in design:
- Timer×Silence confound of TF v3 and symmetric fixed-elapsed-time
  contrasts (Neon formalises what §64c's "open-loop timer not
  distinguished" caveat already stated; the PAUSE_TRUNC_T /
  COMPRESS_0.7 matched-elapsed cells are the operational form).
- Gate-0b superlinearity (a0.5 +0.09 → a1.0 +1.15) and KV-bypass
  null (already in Gate-0/A3 falsifier records).

NEW HYPOTHESES accepted for Phase-0 verification (not believed yet):
- H-clock: items.jsonl bounds may be labelled on D3A3000 generated
  audio, not GT audio — would misalign even unclipped TF v3 cuts.
  Phase 0 check 1 must resolve this before any Q2 cell is queued;
  Q2 anchors to Tend_GT from stit.speech_bounds on GT audio either way.
- H-C-mismatch components: LOPO projection shrinkage into the a0.5
  dead zone, vowel-conditioned direction heterogeneity (mean/median/
  pooled divergence + S-sign inversion), raw-mean off-manifold
  leakage explaining C3. Phase 0 check 3b (cosines, norms,
  alpha_eff per pair) tests the geometry parts on CPU.
- H-EOS-dual sub-causes (replay tail variance vs donor pull vs
  fast-speech misclassification): Phase 0 check 2 decomposes
  free-run PT premature on existing dumps.

REJECTED / NOT ADOPTED as stated:
- None rejected outright. Two scoping adjustments by the coordinator:
  (a) H1 pad 0.24s/25ms fade adopted for the screen, but the
  terminal-phone ASR gate (≤1.5% deletion delta, 0 systematic /q/
  or PT-nasal drops) is a hard pre-training gate — if it fails,
  pad widens to 0.32s and re-audits, per Neon; (b) Track C priority
  order tonight follows GPU economy: Q2 probe (Exp 1) and H1 screen
  (Exp 2) before Track C k=2 cells (Exp 3), all on dgx1 only.

## Tonight queue (dgx1 only, smoke-first per wrapper)

Phase 0 (CPU, 0 GPU-h): (1) Tend clock audit + Tend_GT; (2) PT
premature free-run decomposition on existing dumps; (3a) H1 pool
bounds + terminal-phone audit; (3b) Track C L12 geometry.
Exp 1: Q2 pause/stretch/compress TF probe, Tend_GT-anchored,
D3A3000 x pv, smoke PAUSE_TRUNC_T first.
Exp 2: H1 screen PAR23 -> 1000 trimmed (pad 0.24s) vs existing
D3a@1000 untrimmed control; promote/hold/abandon per Neon rule
adopted into §67 preregistration.
Exp 3: Track C k=2 specificity (norm-matched wrong-mod + random
orthogonal controls, cross-pair transplant, abolition caveat).
H8-lite remains EXCLUDED unless a preregistered reopening trigger
fires. Zero UPB jobs on dgx2.

## NOT verified by this consultation

Any Phase-0 outcome (H-clock above all), bounds accuracy on the
actual pools, LOPO geometry quantities, and every downstream
decision — each needs its own receipt on the final revision.
