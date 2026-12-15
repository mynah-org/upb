# Neon mission review reconciliation — 2026-12-15

Reviewer: Neon High (`gemini-4-neon-high`, effort high, read-only plan mode).
Bundle (5 files, 85,920 bytes): `PROMPT_NEON_MISSION_20261215.md`.
Answer: `NEON_MISSION_20261215.md`. Marker confirmed, rc=0.
Scope note: several Gate-0/B1 numbers were asserted in the prompt but absent
from the inlined receipts at bundle time; they have since been receipted
(`R0_PARENT_RETENTION_20261215.md` addenda) without changing Neon's logic.

## Adopted (with concrete next steps)

1. **Four-test anchor battery before any >100 GPU-h anchor decision**
   (~10–14 GPU-h): (T1) causal composition audit on G1's 20 valid held-out
   vowel cells (2×2 squares + dose sweep, joint host+modifier scoring);
   (T2) backbone activation patching + norm-ratio intervention on
   W2/PXZS (P2 already localises: encoder output adequate, collapse
   downstream; patching + the 1.75× norm-dilution test are the refinement);
   (T3) two-hop retention via B1+B2-A (already the plan, §22/§24);
   (T4) trait-stratified titration cost curves (in-hull French vs
   supported-modifier vs out-of-hull Kabyle q), fitting
   `log T80 ≈ β0 − β1·S1 − β2·H⊥ + β3·nonlinear` before any anchor ROI claim.
   Decision matrix (continue / new anchor / fix-architecture-first) adopted
   as written into the vision document §4 addendum.
2. **Selection objectiveupgrade:** raw host count ≥3 is insufficient —
   collinear hosts confound (Neon's `{tˤ,dˤ,ðˤ}` example). Adopted target:
   D-optimal orthogonal host coverage (logdet over the modifier design
   matrix) + minimal-pair, phonotactic, prosodic and speaker×feature terms
   under hard STIT QC, retrospectively validated on G1/ZS1 calibrated cells
   before any prospective micro-pool training. The shipped coverage tool
   measures the naive layer (hosts/combos/greedy gain); the D-optimal layer
   is the documented next increment, not a silent claim of the current tool.
   Measured motivator (coordinator run, `PHONETIC_COVERAGE_G1_20261215.md`):
   pharyngealized has **0 hosts/0 tokens** in the G1 pool; 6 of 13 modifiers
   fail ≥3 hosts; Kabyle donor adds 5 segments + 20 combos, French +2/+3.
3. **Norm-dilution hypothesis** (modifier norm ~1.75× core, FINDINGS §33):
   core energy share falls 24.6% (s=1) → 12.6% (s=1.5) through summed-vector
   conditioning + LayerNorm. Adopted as a named hypothesis with the
   norm-clamp/window diagnostic in T2 and the subspace-concat mini-anchor
   experiment (Neon Q5.1) gated behind T1/T2 outcomes — not launched now.
4. **Vision revision (recorded as addendum in `docs/UPB_S2S_VISION.md`):**
   train articulatory-feature ASR on **real** receipt-clean speech first
   (not UPB synthesis — echo-chamber risk), solving STIT evaluator blindness
   as the immediate payoff; temporal controller owns the frame/emission
   clock only (semantic planning stays transformer/SSM), explicit
   duration/EOS interface replaces the CFG-coupled binary head; soft
   feature posteriors + constrained prosodic residual instead of hard IPA
   bottleneck (dual-stream alternative kept as competing design).
5. **Stop list adopted:** no naive weight merging for consolidation
   (already MEASURED negative, FINDINGS §29.3), no consonant-composition
   chasing on W2 before the vowel audit, no synthetic-trained ASR, no
   controller on a CFG-brittle EOS head, no constant-LR 4k defaults.

## Not adopted as fact

Neon's quantitative thresholds inside the battery (e.g. vowel joint ≥0.70,
anchor ROI rule, MPI λ weights) are design proposals: they enter future
preregistrations as stated hypotheses to be frozen before runs, not as
established constants. The subspace-concat mini-anchor (Neon Q5.1 Phase B,
~15–22 GPU-h) and G2 basis experiment (Q5.3, ~110–140 GPU-h) are **not
authorised by this reconciliation**; they become preregistrable only after
T1/T2 readouts, per the decision matrix.
