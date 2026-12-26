# Neon reconciliation — 2026-12-27/28 architecture window

Bundle: `NEON_PROMPT.md` (125,650 bytes, 5 files; marker confirmed).
Answer: `NEON_ANSWER_raw.txt`. Neon read the actual
`upbn/encoder.py` excerpts, `composer_prototype.py` + results JSON, and
full PLASTICITY/ARTICULATORY/JOINT design docs as of bundle time.
Bundle-time staleness (Neon could not see): COMPOSER_AUDIT.md landed
after the bundle; PLASTICITY_DESIGN.md's grad_conflict correction
(R9-GC-W1-DROP-4K ran historically: NO_CONFLICT + SCOPE_DIFFERS,
top-12 layers 0,13–23) also landed after. Q2 confounder 3 ("never
run") is therefore partially stale — layer-selection validity remains
unproven either way.

Verdicts: Q1 composer DROP · Q2 plasticity REVISE · Q3 recognizer
REVISE · Q4 joint supervision DROP (Stage 1 only; residual screen
survives as standalone diagnostic).

## Contradictions C1–C9 (all verified in text/code by coordinator)

- C1 L1 "strictly additive" false (mod_gate multiplicative; inter
  frozen at parent non-zero): CONFIRMED+FIXED (PLASTICITY §8.1).
- C2 prototype omits mod_gate/inter; additive-extra pathway is
  algebraically plain additive: CONFIRMED+LIMITATION (recorded in
  COMPOSER_AUDIT amendment; prototype discriminates the math, not the
  deployed map).
- C3 U=0 replacement ≠ step-0 identity on trained parents:
  CONFIRMED+FIXED (PLASTICITY §8.2; augment-only options stated).
- C4 KAEJ2AR2 anchor: zero AR headroom + failed H1 + n=14–16 →
  §5 experiment non-discriminating: CONFIRMED+FIXED (replaced by
  DE→ES both-seeds powered step or enlarged ka panel, PLASTICITY §8.3).
- C5 trait bit vs grouped head mismatch (+ "3-way" for 4 values):
  CONFIRMED+FIXED (ARTICULATORY amendment: 4-way grouped laryngeal
  per place; bits only for non-exclusive traits).
- C6 coronal failure was in-place multiclass, not binary:
  CONFIRMED+FIXED (falsifier reframed: REAL-audio host-held-out first,
  codec tier second leg).
- C7 aspirated⇒obstruent hard mask false (breathy sonorants mʰ/nʰ/lʰ):
  CONFIRMED+FIXED (mask graded to soft prior).
- C8 D §5 "control unchanged/one variable" vs §1.4 augmentations:
  CONFIRMED (subsumed by Q4 DROP).
- C9 D per-step grad-norm monitoring vs single backward:
  CONFIRMED (subsumed by Q4 DROP; periodic diagnostics + static λ
  would be the honest form in any reopening).

## Q1 Composer — DROP (bilinear LAN experiment)

Neon core points accepted: Regime-A gauge instability (rep1 0.0436 >
40× noise floor ~0.0010) kills unregularized bilinear even under
additive truth; Regime C (structured generic nonlinearity) is the
realistic phonetic prior and bilinear loses there; the 24-layer
transformer already supplies interaction capacity, so front-end
interaction is an inductive-bias regularizer where bilinear overfits
scarce combos. Surviving form: existing mod_gate + inter MLP as L2.
Reopening: 0-GPU-h real-data LOCO residual audit (≥3 modifiers, real
phonetics_v2 vectors, cached XLS-R/backbone features): bilinear must
beat inter-MLP(dropout) by ≥15% relative LOCO MSE without regressing
additive-only pairs. Coordinator rerun of prototype matches quoted
numbers exactly (A 0.0003/0.0212, B 0.1616/0.0007, C 0.1378/0.2034).

## Q2 Plasticity — REVISE (adopted with §8 amendment)

Accepted: L1 redefinition; transplant correction; §5 redesign
(DE→ES seeds 11+23, per-group clip parity, out_eos sub-arm explicit,
grad_conflict top-K vs prior band); STOP-flat power caveat (n≥60
panels or priced INCONCLUSIVE; conjunction relaxed with explicit
missingness). Graft-vs-freeze separation and L1–L4 ladder stand.
Drop criterion for L3 recorded in §8.4.

## Q3 Articulatory recognizer — REVISE (adopted with amendment)

Accepted: grouped 4-way laryngeal heads; REAL-first host-held-out
falsifier (0 GPU-h cached features, ka↔am cross-lang, hull +
generated-plain TTS FA at frozen real thresholds); graded mask;
closed-vocab localizer limits recorded (collapse-PER .583, 20 ms
median span; TTS-domain FA .40/.18/.79). P1+P4 proceed to LAN
preregistration drafting; P3 (new recognizer) stays rejected; P2
(Mimi-latent head) stays on hold. STIT pin unchanged (local STIT
differs from pin only by experimental ctc_completeness per C §0 —
modules read are pin-identical).

## Q4 Joint supervision — DROP Stage 1

Accepted in full (inverted gate, TF plan≡realization collinearity,
C8/C9 confounders, words[] gaps PT 3/196 / Kabyle 0/412 / EN 110/327
invalid, 0/30+0/18 headroom vs 8–15 GPU-h). Residual screen remains
the only queued EOS-supervision item, as standalone diagnostic with
20261227 preconditions. Reopening conditions in JOINT amendment.
Neon's "155.97 GPU-h remaining" used the doc-quoted 224.022; formal
guard reading remains 222.552/380 (residue 157.448) — no change.

## Net effect on LAN queue

Added Stage-0 CPU items: composer residual LOCO audit (0 GPU-h);
trait-head REAL host/cross-lang falsifier (0 GPU-h, cached features);
words[] coverage/EN-invalid audit (0 GPU-h). Plasticity L3-vs-L4
queued only in redesigned DE→ES form (both seeds) after Stage-0
panel/power checks. Removed: bilinear matched-pair GPU experiment;
joint-supervision Stage 1. Ledger unchanged (no empirical finding
altered; design decisions recorded in PLAN §13.35).
