# Revise the DGX2 track: shared-backbone consolidation, not language routing

Your plan for tonight (`../evidence/EXECUTION_PLAN.md`, `QUEUE.tsv`) got a conditional GO from the owner. DGX1 is
approved as designed: A10, A20 as genuine compositional acquisition, a reasonable effort to enable A30, and A31 / the
other alternatives kept as conditional branches.

For DGX2 the owner changed direction. Revise only the DGX2 track. You are still the independent co-researcher; push
back with evidence where you disagree. Raw evidence, read-only: `../../20261204_audit/evidence/`, including
`notes/integration/` (earlier proposals: Fable, Neon, DeepSeek), IDEA_INVENTORY, the cumulative3 / C-MERGE code and
readouts, and the KC / B11 / KR runs.

## Owner direction for DGX2 (binding)

- Language-specific routing (Tamil → B11, the rest → Mixed23) may exist only as a temporary internal alpha fallback
  and experimental control. It is NOT the architecture and must NOT consume most of the overnight budget.
- The objective stays:
  - one shared acoustic backbone;
  - cumulative phonetic capability acquisition;
  - cross-language reuse;
  - minimal, optional language-specific calibration;
  - no separate acoustic adaptation per language.
- Keep B10 (the prompt / guidance / F screen) and the useful encoder-integration experiments.
- Prioritise actual **shared-backbone consolidation and preservation**. Consider:
  - the C-MERGE findings (additive Tamil + Kabyle descriptive retention: q Δd −.041, ðˤ −.054; Tamil ɻ sensitive to
    missing-data handling; amendment-2 readout possibly finished — look for `cumulative3/out_cmerge_A2/`);
  - targeted replay, including fixing the per-item replay damage the pooled gate missed (Polish item 1:
    B11 PER .79 with vowel loops vs base .46);
  - selective layer updates;
  - gradient-conflict mitigation;
  - phonetic-conditioned interventions;
  - specialist-to-shared-backbone distillation (the Tamil and Kabyle specialists as teachers, one shared student);
  - joint vs sequential consolidation;
  - the earlier merge fallback ladder (`PREREG_CMERGE.md` amendment 1: per-delta coefficients, TIES / conflict
    layers, short consolidation fine-tune on balanced replay, realignment after the merge).
- **The matched G2P micro-training (G2PMT, 5 jobs, ≈2.84 GPU-h) MUST run tonight** if its training data passes the
  integrity checks (it already has PREP_PASS). Its scientific value is independent of frontend deployment readiness.
  Fit it by cutting lower-priority routing validation.
- Budget: still 9.75 GPU-h for DGX2 until the Saturday 11:00 UTC review. That includes the remainder of the running
  U7G evaluation and G2PMT.
- Older pending jobs (DeepSeek DS1 / DS2, Fable / Neon A05–A12, B20-atomic, G10) are preserved in the registry with
  their rationale. Say which, if any, deserve a slot.
- No default-behaviour changes and no public release.

## Deliverables (in your working directory)

- `DGX2_PLAN_REVISED.md`: ordered slots with exact parents / data / configs / caps / ETAs, decision rules,
  on_pass / on_fail / on_inconclusive, and ready fallbacks. State the single Sunday question for DGX2 under the new
  objective.
- `DGX2_QUEUE.tsv`: same columns as before.
