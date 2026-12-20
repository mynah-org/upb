# EOS target-end-truth arm — design sketch (§61 candidate, 2026-12-20)

Status: DESIGN SKETCH. Preregistration proper after §60 harvest;
implementation + independent review before queueing.

## Rationale (evidence-fixed)

- PV late-stop is parent-inherited (74–79% item persistence,
  `reviews/20261220_eos_cpu/EOS_CPU.md`) and bias-incurable on dumps.
- §44 TRIM precedent: trimming donor AND replay targets at
  speech_bounds energy-end +0.15 s was the design, but SEQ46-03
  (ledger) found the s23 arm donor-only trimmed → verdict
  INCONCLUSIVE. Neon #15 Q2a: trim BOTH acquisition and PV replay
  targets; trimming only the new language leaves PV untouched.
- Q3-3 addendum: late items are fast-speech, early items slow-speech
  (duration-prior hypothesis) — trimming sharpens the content-end
  boundary the head can learn from.

## Arm (single variable vs B3b)

- Recipe: B3b exact (parent TRIM25P-S23, 2000 steps natural AR donor
  share 0.25, standard replay, seed 23 first for matched comparison;
  seed 11 replicate only if s23 signals).
- Targets: AR donor + ALL replay rows (PV/DE/ES/PT) audio trimmed at
  content end (speech_bounds energy-end +0.15 s; rows with trail
  <0.1 s verbatim — §44 form). New trimmed audio = new files with
  hashes; originals untouched. Manifests regenerated with trimmed
  paths + per-row trail/reject receipt (fail-closed on trim errors).
- Controls: B3b (whole-file targets, §59) matched seed/recipe/panels.

## Endpoints / decision inputs (no promotion in this arm)

- Primary: EOS diagnose PV late rate + PT premature (official
  diagnose estimand) vs B3b/parent; caps 8-seed rate.
- Guard: AR PER + q/ʕ probe non-inferiority vs B3b (trimming must not
  cost acquisition); PT/DE/ES retention legs unchanged forms.
- Falsifier: PV late unchanged (±5pp) ⇒ trailing-target-ends are not
  the PV late driver at this dose; next EOS step is Q2c rollout-state
  head refit as diagnostic, not recipe change.

## Prep owed before queueing

1. Trimming manifest builder (worker CPU, STIT speech_bounds) +
   receipt with per-row hashes; symmetric deploy by hash.
2. Builder asserts: every row's audio path exists, trimmed duration
   ≤ original, trail distribution reported; donor-only-trim defect
   (SEQ46-03) covered by a regression test on row counts per language.
3. Independent review of the builder; §61 preregistration text.
